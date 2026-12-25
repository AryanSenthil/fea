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
rim of a round face or of a hole meshed with curved elements. Such a facet is cut in small flat triangles to find what
lies on what: ``CURVED_DIVISIONS`` along each edge, and those with a side on a curved edge again and again, until
``CURVED_DIVISIONS * 2**RIM_HALVINGS`` straight parts follow that edge (fewer where it is curved only a little, see
``SLIGHT_CURVE``). The small triangles of a dependent facet that the outline of the other side crosses are cut as finely
(``_finer_at_outline``). The integrals use the true curved facets on both sides: the points of the rule are mapped with the
quadratic map and found on the other facet by Newton's method, and the facet has a dual matrix of its own. What the
flat triangles miss of the true shapes is the error of such a joint. Measured against an independent calculation on
round faces whose rims are divided differently: the weights are off by 5e-5 at rims of 8 and 12 edges and by 1e-5 or
less from 16 edges on, and the covered share of a facet by 5e-5 and 1.3e-5. Where the outlines cross facets, on round
faces moved against each other by up to 3 % of their radius, the weights are off by up to 1.8e-4 at rims of 8 and 12 edges
and 5e-5 at 16 and 24, and the shares by up to 1e-4. ``TieReport.transfer_defect`` gives an estimate for each joint of what
this costs, which is no bound. An edge that is curved so strongly that its facet is nearly folded over is refused
(``FOLD_MIN``). The refusals carry the codes ``tie_*``.

Why curved faces are refused although they could be built: measured on two concentric rings with curved elements, stress and
displacement under pressure come out right, but the two sides are not the same surface, so a tied pair that is free to
move resists its rotations (7e-7 to 1e-5 of the seventh eigenvalue with 32 and 48 elements around, where the limit is
1e-10). The default position tolerance does not reach over coarse curved facets either. See tests/fem/test_ties_curved.py.

``tie_pairing`` gives the integration points of a joint with their place on both sides and their weights, for
integrals of any other field over the joint.

``build_tied_constraints`` takes the place of ``fea.fem.constraints.build_constraints`` for a study that may hold
ties, and ``unsupported`` says beforehand whether it will refuse them. Both ask the same function (``_judge``), so
they cannot disagree. What was worked out for a joint is kept with the mesh (``_ties``) and used again while the
mesh, the contacts, the supports and the options stay the same.
"""

from __future__ import annotations

import functools
import hashlib
import itertools
import logging
import math
import threading
import weakref
from collections import OrderedDict
from dataclasses import dataclass, field, replace
from typing import Any

import numpy as np
import scipy.sparse as sp

from fea.core.errors import FeaError, InputError, MeshError, NotSupportedError
from fea.core.mesh import Mesh
from fea.core.study import THERMAL_TYPES, EdgeDisplacement, StudySpec, StudyType
from fea.fem.constraints import NEEDS_FULL_RESTRAINT, Constraints, build_constraints, support_edge_nodes
from fea.fem.mpc import DofRelation, NodeRelation, TiedConstraints, compose
from fea.fem.shape import tri6_shape, tri_rule_degree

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
                             "stress passes exactly) or collocation (as CalculiX *TIE; the stress at the joint can be wrong by tens of "
                             "percent on meshes that do not match)."),
    "tie_dependent": ("auto", "Which side of a bonded contact follows the other: a, b, or auto (the side without supports, else the finer "
                              "mesh, else the smaller area)."),
    "tie_position_tolerance": (None, "Largest distance in m between the two sides of a bonded contact that still counts as touching. "
                                     "Not given: 2.5 % of the element edge length of the dependent side."),
}

#: Default position tolerance as a share of the edge length of the dependent side. The CalculiX path writes the same distance
#: on its ``*TIE`` card; CalculiX's own default is smaller (3.7e-5 m was measured where this rule gives 1.79e-4 m).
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
#: divided differently: with curved edges every facet is covered to 0.997 from 8 edges on; with straight edges the least
#: cover is 0.84 for a coarser rim of 16 edges, 0.90 for 20 and 0.93 for 24. This limit may only ever be raised.
COVER_FLOOR = 0.9
#: Mortar: a weight larger than this means a dual integral has almost vanished; the tie is refused, not built.
#: The largest weight measured on joints that are fully covered is 1.06 on regular meshes and 1.4 on 800 pairs of
#: random triangulations; on 400 joints covered to between ``COVER_FLOOR`` and 1 it is 1.33.
WEIGHT_MAX = 3.0
#: Mortar: a facet that is covered in part, or that has a curved edge on either side, gets dual functions of its own
#: from the mass matrix of its modified functions over the part of it that is tied. A condition number of that matrix
#: above this means the functions can hardly be told apart there; the tie is refused, not built. Measured: 11.4 for a
#: whole facet with straight edges, 12.8 at most on round faces with curved rims of 8 to 40 edges, 42 for a facet that
#: is covered to ``COVER_FLOOR`` and misses a corner. With the cover limit taken away it is 120 where the largest weight
#: reaches ``WEIGHT_MAX``, so this limit is a net behind the other two.
CONDITION_MAX = 1e3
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
#: A facet with curved edges is cut in this many parts along each edge to find what it lies on (a multiple of 8: the
#: report measures a joint a second time with half as many, and ``SLIGHT_CURVE`` takes a quarter). Where facets of the
#: other side meet inside such a facet, the error of the weights falls with the fourth power of this number; where the
#: outline of the other side crosses it, with the square (measured from 4 to 16 parts: 14 to 23 times smaller).
CURVED_DIVISIONS = 8
#: Every small triangle of such a facet that has a side on a curved edge is halved this many times at that side, so a
#: curved edge is followed by ``CURVED_DIVISIONS * 2**RIM_HALVINGS`` straight parts. Where two curved rims lie on each
#: other, the error of the weights and of the cover falls with the square of that number. Measured on round faces with
#: rims of 8 and 12 edges: weights off by 2.5e-3 without any halving and by 5e-5 with three; with 16 and 24 edges by
#: 6.4e-4 and 8e-6. A tile of the dependent side that the outline of the other side crosses is cut in four up to this many
#: times as well, until it puts the outline as near to its place as those straight parts follow a curved edge. Without
#: that the weights were off by up to 8e-4 on round faces moved against each other.
RIM_HALVINGS = 3
#: A facet whose mid-side nodes are no farther from the middle of their edges than this share of the edge (a round rim
#: of 40 edges or more) is cut in half as many parts, and one at a quarter of this in a quarter as many: the less an
#: edge is curved, the fewer parts give the same error. Measured: with this rule the weights of round faces with rims
#: of 40 and 60 edges are off by 6e-6 (1.3e-6 with all parts), and no joint measured below the limit by more.
SLIGHT_CURVE = 0.02
#: A facet whose area per unit of reference area falls anywhere below this share of its largest value has an edge that
#: is curved so strongly that the facet is nearly folded over; the joint is refused. The share is 1 for straight edges,
#: 0.55 at a round rim of 8 edges and 0.67 to 0.74 at one of 12. At zero or less the facet is folded: two of its points
#: lie in one place, no weights are right for it, and the report showed an error of 3e-5 only. Measured on rims whose
#: mid-side nodes were pushed further: down to 0.31 the weights agree with an independent calculation to 6e-5 and the
#: report says 10 to 15 times the true error; at 0.12 the two agree to 1e-5, which is as far as that calculation is
#: sure of itself there. The limit keeps a distance from the fold.
FOLD_MIN = 0.2
#: Steps of Newton's method to find a point on a facet with curved edges.
NEWTON_STEPS = 25
#: Two facets that lie on each other count as parallel when the sine of the angle between them is below this.
#: A wedge-shaped gap that stays inside the default position tolerance over a joint one element wide has 0.027.
#: Two prisms with flat faces around, one inside the other and turned by half a face, pass this limit from 63 faces per
#: turn on (62 are refused): such a joint is tied as it is meshed, its two sides are up to 1.5 % of an element edge
#: apart, and the report notes the gap that varies. Nothing in the report measures what the corners cost there.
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
#: A tied node farther than this share of the dependent edge from the place it follows is named in the report. It is
#: the default position tolerance, so the note appears where a study asks for a larger one. A gap that is the same
#: everywhere does not disturb a uniform stress; what it costs is the moment of the tie forces about the distance.
SHIFT_NOTE = 0.025
#: Facet pairs handled at a time when the overlaps are cut, and pieces at a time when they are integrated.
PAIR_CHUNK = 200_000
#: Sets of ties kept per mesh (one per combination of contacts, supports and options).
KEPT_PER_MESH = 4

_RESOLVE_HINT = "run fea.core.study.resolve_study on the study before building a tie"

__all__ = [
    "AREA_TIE_TOL", "CONDITION_MAX", "COVER_FLOOR", "COVER_MIN", "DUAL_ALPHA", "EXTRA_OPTIONS", "MESH_TIE_TOL", "TRI6_DUAL",
    "TRI6_MODIFY", "WEIGHT_MAX", "TieOptions", "TiePairing", "TiePlan", "TieProblem", "TieReport", "build_tied_constraints",
    "choose_dependent", "collocation_weights", "mortar_weights", "option_prefix", "plan_ties", "supported_nodes", "tie_options",
    "tie_pairing", "tie_relation", "tie_report", "tri6_dual", "tri6_modified", "unsupported",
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
        raise InputError(f"{what} selects no faces", code="no_faces", hint="give it the id of at least one face of the mesh")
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
    facet does not make every small one a candidate. ``fea.ccx._reactions.tie_points`` finds the places of tied nodes with it.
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
    """How far the three mid-side nodes of six-node triangles (n, 6) are from the middle of their edges, as a share of
    the edge (n, 3), and the part of that distance that points out of the plane of the corners (n, 3)."""
    x = nodes[tris]
    first, second = x[:, [0, 1, 2]], x[:, [1, 2, 0]]
    off = x[:, 3:] - 0.5 * (first + second)
    length = np.linalg.norm(second - first, axis=2)
    normal = _frames(x[:, :3])[3]
    return np.linalg.norm(off, axis=2) / length, np.abs(np.einsum("nki,ni->nk", off, normal)) / length


#: The corners of a whole facet in its reference coordinates.
_WHOLE_FACET = np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]])
_WHOLE_FACET.flags.writeable = False


@dataclass(eq=False)
class _Tiles:
    """Flat triangles that stand for the facets of a side when it is cut: a facet with straight edges is one tile, a
    facet with curved edges many tiles whose corners lie on it (``_tile_pattern``)."""

    curved: np.ndarray  # (n_facets,) the facet has curved edges
    facet: np.ndarray  # (t,) position of the facet of each tile
    ref: np.ndarray  # (t, 3, 2) corners of the tile in the reference coordinates of its facet
    corners: np.ndarray  # (t, 3, 3) m


@functools.cache
def _tile_pattern(divisions: int, halvings: int, curved: tuple[bool, bool, bool]) -> np.ndarray:
    """The tiles of a facet whose edges ``curved`` (corner 0 to 1, 1 to 2, 2 to 0) are curved, as corners in its
    reference coordinates (t, 3, 2). The reference triangle is cut in ``divisions`` parts along each edge. A flat tile
    misses the facet by the height of the arc over its side on a curved edge, and that height falls with the square of
    the side: so every tile with a side on a curved edge is halved ``halvings`` times at that side, through its
    opposite corner. The tiles of two facets that share an edge still meet in the same points."""
    n = divisions
    cells = [((i, j), (i + 1, j), (i, j + 1)) for i in range(n) for j in range(n - i)]
    cells += [((i + 1, j), (i + 1, j + 1), (i, j + 1)) for i in range(n - 1) for j in range(n - 1 - i)]
    on_edge = (lambda p, q: p[1] == 0 and q[1] == 0, lambda p, q: p[0] + p[1] == n and q[0] + q[1] == n,
               lambda p, q: p[0] == 0 and q[0] == 0)
    tiles: list[list[tuple[float, float]]] = []

    def cut(corners: list, depth: list[int]) -> None:
        k = max(range(3), key=depth.__getitem__)
        if depth[k] == 0:
            tiles.append(corners)
            return
        a, b, c = corners[k], corners[(k + 1) % 3], corners[(k + 2) % 3]
        mid = (0.5 * (a[0] + b[0]), 0.5 * (a[1] + b[1]))
        cut([a, mid, c], [depth[k] - 1, 0, depth[(k + 2) % 3]])
        cut([mid, b, c], [depth[k] - 1, depth[(k + 1) % 3], 0])

    for cell in cells:
        sides = [(cell[k], cell[(k + 1) % 3]) for k in range(3)]
        depth = [halvings if any(curved[e] and on_edge[e](p, q) for e in range(3)) else 0 for p, q in sides]
        cut([(p[0] / n, p[1] / n) for p in cell], depth)
    out = np.array(tiles, dtype=np.float64)
    out.flags.writeable = False  # kept and shared
    return out


def _cutting(mesh: Mesh, tris: np.ndarray, divisions: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """How six-node facets (n, 6) are cut: which of their edges are curved (n, 3), the largest distance of a mid-side
    node from the middle of a curved edge as a share of that edge (n,), and the parts along each edge (n,)."""
    off, out = _mid_node_offsets(mesh.nodes, tris)
    flat = (out <= OUT_OF_PLANE_TOL).all(axis=1)  # a facet that bulges is refused later, so it is not worth cutting up
    bent_edges = (off > MID_NODE_TOL) & flat[:, None]
    # the less a facet is curved, the fewer parts it needs for the same error (see SLIGHT_CURVE)
    worst = np.where(bent_edges, off, 0.0).max(axis=1, initial=0.0)
    parts = np.full(len(tris), divisions, dtype=np.int64)
    for limit in (SLIGHT_CURVE, 0.25 * SLIGHT_CURVE):
        parts[worst <= limit] //= 2
    return bent_edges, worst, np.maximum(parts, 1)


def _tiles(mesh: Mesh, tris: np.ndarray, divisions: int, halvings: int) -> _Tiles:
    bent_edges, _, parts = _cutting(mesh, tris, divisions)
    code = bent_edges @ np.array([1, 2, 4])
    straight = np.flatnonzero(code == 0)
    facet, ref, corners = [straight], [np.broadcast_to(_WHOLE_FACET, (straight.size, 3, 2))], [mesh.nodes[tris[straight, :3]]]
    for value, count in np.unique(np.column_stack([code, parts])[code > 0], axis=0).tolist():
        bent = np.flatnonzero((code == value) & (parts == count))
        small = _tile_pattern(count, halvings, tuple(bool(value & bit) for bit in (1, 2, 4)))
        facet.append(np.repeat(bent, len(small)))
        ref.append(np.tile(small, (bent.size, 1, 1)))
        corners.append(np.einsum("tk,fki->fti", tri6_shape(small.reshape(-1, 2)), mesh.nodes[tris[bent]]).reshape(-1, 3, 3))
    return _Tiles(curved=code > 0, facet=np.concatenate(facet), ref=np.concatenate(ref), corners=np.concatenate(corners))


def _as_polynomials(x: np.ndarray) -> np.ndarray:
    """Six-node triangles with nodes ``x`` (n, 6, d) as polynomials of their reference coordinates r and s: the
    coefficients (6, n, d) of 1, r, s, r^2, r s and s^2. The same map as the shape functions give, cheaper to evaluate."""
    x0, x1, x2, x3, x4, x5 = (x[:, k] for k in range(6))
    return np.stack([x0, 4.0 * x3 - 3.0 * x0 - x1, 4.0 * x5 - 3.0 * x0 - x2, 2.0 * (x0 + x1) - 4.0 * x3,
                     4.0 * (x0 - x3 + x4 - x5), 2.0 * (x0 + x2) - 4.0 * x5])


def _positions(poly: np.ndarray, r: np.ndarray, s: np.ndarray) -> np.ndarray:
    """The points of triangles given as ``_as_polynomials`` at reference coordinates ``r`` and ``s``, which have the
    shape of the coefficients ``poly[k]`` or one that goes with it."""
    return poly[0] + r * (poly[1] + r * poly[3] + s * poly[4]) + s * (poly[2] + s * poly[5])


def _slopes(poly: np.ndarray, r: np.ndarray, s: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The derivatives of ``_positions`` by ``r`` and by ``s``."""
    return poly[1] + 2.0 * r * poly[3] + s * poly[4], poly[2] + r * poly[4] + 2.0 * s * poly[5]


def _tile_areas(mesh: Mesh, tris: np.ndarray, tiles: _Tiles, flat: np.ndarray) -> np.ndarray:
    """The areas (t,) of the parts of the facets that the tiles stand for, m^2: ``flat``, those of the tiles, where the
    facet has straight edges. They add up to the area of the facet whichever of its tiles are cut further."""
    out, mine = flat.copy(), np.flatnonzero(tiles.curved[tiles.facet])
    if mine.size:
        points, weights = tri_rule_degree(2)  # the degree of the area per unit of reference area
        a, b, c = (tiles.ref[mine][:, None, k] for k in range(3))
        at = a + points[None, :, :1] * (b - a) + points[None, :, 1:] * (c - a)
        out[mine] = _stretch(_as_polynomials(mesh.nodes[tris])[:, tiles.facet[mine]], at) @ weights * _signed_twice_area(tiles.ref[mine])
    return out


def _outline(mesh: Mesh, tris: np.ndarray, divisions: int, halvings: int) -> np.ndarray:
    """The outline of a side as straight segments (s, 2, 3), m: the edges that only one of its six-node facets (n, 6) has,
    and those where two facets that are not parallel meet. A curved edge is followed by as many segments as ``_tiles``
    gives it, through the same points."""
    bent_edges, _, parts = _cutting(mesh, tris, divisions)
    ends = np.sort(tris[:, np.array(_TRI6_EDGES)].reshape(-1, 2), axis=1)
    _, which, count = np.unique(ends, axis=0, return_inverse=True, return_counts=True)
    which = which.reshape(-1)
    normal = np.repeat(_frames(mesh.nodes[tris[:, :3]])[3], 3, axis=0)
    mean = np.zeros((count.size, 3))
    np.add.at(mean, which, normal)
    apart = np.linalg.norm(normal - (mean / count[:, None])[which], axis=1)
    rim = np.flatnonzero((count[which] == 1) | (apart > FACET_ANGLE_TOL))
    facet, edge = np.divmod(rim, 3)
    first, second = np.array(_TRI6_EDGES)[edge].T
    x0, x1, mid = mesh.nodes[tris[facet, first]], mesh.nodes[tris[facet, second]], mesh.nodes[tris[facet, 3 + edge]]
    pieces = np.where(bent_edges[facet, edge], parts[facet] * 2**halvings, 1)
    out = [np.zeros((0, 2, 3))]
    for value in np.unique(pieces).tolist():
        mine = pieces == value
        t = (np.arange(value + 1) / value)[None, :, None]
        a, b, m = x0[mine][:, None], x1[mine][:, None], x0[mine][:, None] if value == 1 else mid[mine][:, None]
        line = (1.0 - t) * (1.0 - 2.0 * t) * a + t * (2.0 * t - 1.0) * b + 4.0 * t * (1.0 - t) * m
        out.append(np.stack([line[:, :-1], line[:, 1:]], axis=2).reshape(-1, 2, 3))
    return np.concatenate(out)


def _finer_at_outline(mesh: Mesh, tris: np.ndarray, tiles: _Tiles, outline: np.ndarray, reach: float, divisions: int,
                      halvings: int) -> _Tiles:
    """The tiles of the dependent side, cut further where the outline of the other side (``_outline``) crosses them.

    A tile lies on its curved facet at its corners only. Between them its points are up to an eighth of the facet's
    second derivative times its size squared from where they belong, so an outline that crosses it is put in the
    wrong place by as much, and with it the end of the tied part. Where that is more than the arc over one of the
    ``parts * 2**halvings`` straight parts of a curved edge, the tile is cut in four, up to ``halvings`` times. The
    tiles of a facet fill its reference triangle whichever of them are cut, so nothing is counted twice or left out."""
    if not tiles.curved.any() or not len(outline):
        return tiles
    _, worst, parts = _cutting(mesh, tris, divisions)
    x = mesh.nodes[tris]
    edge = np.linalg.norm(x[:, [1, 2, 0]] - x[:, [0, 1, 2]], axis=2).max(axis=1)
    allowed = worst * edge / (parts * 2.0**halvings) ** 2 * (1.0 + 1e-9)
    poly = _as_polynomials(x)
    middle, half = outline.mean(axis=1), 0.5 * np.linalg.norm(outline[:, 1] - outline[:, 0], axis=1)
    facet, ref, corners = [], [], []
    here = tiles.curved[tiles.facet]
    left = (tiles.facet[~here], tiles.ref[~here], tiles.corners[~here])
    now = (tiles.facet[here], tiles.ref[here], tiles.corners[here])
    for _ in range(halvings):
        wrong = _outline_error(poly, *now, outline, middle, half, reach)
        crossed = wrong > allowed[now[0]]
        for total, part in zip((facet, ref, corners), now, strict=True):
            total.append(part[~crossed])
        if not crossed.any():
            now = tuple(part[:0] for part in now)
            break
        a, b, c = (now[1][crossed][:, k] for k in range(3))
        ab, bc, ca = 0.5 * (a + b), 0.5 * (b + c), 0.5 * (c + a)
        small = np.stack([np.stack(corner, axis=1) for corner in ((a, ab, ca), (ab, b, bc), (ca, bc, c), (ab, bc, ca))], axis=1).reshape(-1, 3, 2)
        owner = np.repeat(now[0][crossed], 4)
        now = (owner, small, _positions(poly[:, owner, None], small[:, :, :1], small[:, :, 1:]))
    return _Tiles(tiles.curved, *(np.concatenate([first, *total, last]) for first, total, last in zip(left, (facet, ref, corners), now, strict=True)))


def _outline_error(poly: np.ndarray, facet: np.ndarray, ref: np.ndarray, corners: np.ndarray, outline: np.ndarray, middle: np.ndarray,
                   half: np.ndarray, reach: float) -> np.ndarray:
    """How far (m) each tile puts the outline segments that cross it from their true place, at right angles to them (t,);
    zero where none does. ``middle`` and ``half`` are the middles of the segments and half their lengths."""
    out = np.zeros(facet.size)
    centre = corners.mean(axis=1)
    tile, line = _candidate_pairs(centre, np.linalg.norm(corners - centre[:, None], axis=2).max(axis=1), middle, half, reach)

    def missed(of: np.ndarray, r: np.ndarray, s: np.ndarray) -> np.ndarray:
        """The point of the facet less the point of the tile at reference coordinates ``r``, ``s`` (n, q) of the tile."""
        mine, x = ref[of], corners[of]
        share = np.stack([1.0 - r - s, r, s], axis=2)
        at = share @ mine
        return _positions(poly[:, facet[of], None], at[:, :, :1], at[:, :, 1:]) - share @ x

    # An outline comes near few of the tiles of a large side: only these are worked out, those of so many pairs at a time. ``back`` is
    # the row of each pair in them.
    for start in range(0, tile.size, PAIR_CHUNK):
        every, back = np.unique(tile[start : start + PAIR_CHUNK], return_inverse=True)
        segment = line[start : start + PAIR_CHUNK]
        origin, g1, g2, normal, _ = _frames(corners[every])
        # the tile is taken wider by what it misses of its facet, so that an outline between two tiles is not overlooked
        side = missed(every, np.tile([0.5, 0.5, 0.0], (every.size, 1)), np.tile([0.0, 0.5, 0.5], (every.size, 1)))
        wide = np.maximum(np.abs(np.einsum("tqi,ti->tq", side, g1)), np.abs(np.einsum("tqi,ti->tq", side, g2))).max(axis=1)[back]
        rel = outline[segment] - origin[back][:, None]
        r, s = np.einsum("pci,pi->pc", rel, g1[back]), np.einsum("pci,pi->pc", rel, g2[back])
        begin, end = np.zeros(back.size), np.ones(back.size)
        for value in (r + wide[:, None], s + wide[:, None], 1.0 - r - s + 2.0 * wide[:, None]):
            change = value[:, 1] - value[:, 0]
            where = -value[:, 0] / np.where(change != 0.0, change, 1.0)
            begin = np.where(change > 0.0, np.maximum(begin, where), begin)
            end = np.where(change < 0.0, np.minimum(end, where), end)
            end = np.where((change == 0.0) & (value[:, 0] < 0.0), -1.0, end)
        hit = np.flatnonzero(end > begin)
        own, along = every[back[hit]], outline[segment[hit], 1] - outline[segment[hit], 0]
        t = np.stack([begin[hit], 0.5 * (begin[hit] + end[hit]), end[hit]], axis=1)
        off = missed(own, r[hit, :1] + t * (r[hit, 1:] - r[hit, :1]), s[hit, :1] + t * (s[hit, 1:] - s[hit, :1]))
        across = np.cross(normal[back[hit]], along)
        across /= np.maximum(np.linalg.norm(across, axis=1), np.finfo(np.float64).tiny)[:, None]
        np.maximum.at(out, own, np.abs(np.einsum("pqi,pi->pq", off, across)).max(axis=1))
    return out


def _least_stretch(nodes: np.ndarray, tris: np.ndarray) -> np.ndarray:
    """The smallest area per unit of reference area on six-node triangles (n, 6), seen along the normal of their
    corners, as a share of the largest: 1 where the edges are straight, zero or less where the facet is folded over. It
    is a bound from below. In the plane that area is a polynomial of degree 2, which is never below the smallest of
    its control values: its values at the corners, and twice the value at a mid-side point less the mean of the two
    ends."""
    x = nodes[tris]
    normal = _frames(x[:, :3])[3]
    poly = _as_polynomials(x)
    at = np.array([(0.0, 0.0), (1.0, 0.0), (0.0, 1.0), (0.5, 0.0), (0.5, 0.5), (0.0, 0.5)])
    values = np.stack([np.einsum("ni,ni->n", np.cross(*_slopes(poly, r, s)), normal) for r, s in at], axis=1)
    control = 2.0 * values[:, 3:] - 0.5 * (values[:, [0, 1, 2]] + values[:, [1, 2, 0]])
    return np.minimum(values[:, :3].min(axis=1), control.min(axis=1)) / values.max(axis=1)


def _on_curved(x: np.ndarray, target: np.ndarray, g1: np.ndarray, g2: np.ndarray, round_off: float,
               start: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Reference coordinates (n, q, 2) of points ``target`` (n, q, 3) on six-node triangles with nodes ``x`` (n, 6, 3), seen
    along the direction at right angles to ``g1`` and ``g2`` (n, 3); and which of them were found (n, q). Newton's method,
    started from ``start`` (n, q, 2) or, without it, from the coordinates that the slopes at the first corner give; a
    point is left alone as soon as it is found, so a facet with straight edges costs one step. The map of a facet with
    curved edges takes two points to the same place, one of them outside the facet: a start near the true point finds
    the true one."""
    n, nq = target.shape[:2]
    axes = np.stack([g1, g2], axis=1)
    poly = _as_polynomials(np.einsum("nki,nci->nkc", x - x[:, :1], axes))  # (6, n, 2); the first is zero
    goal = np.einsum("nqi,nci->nqc", target - x[:, :1], axes).reshape(-1, 2)
    facet = np.repeat(np.arange(n), nq)

    def solve(first: np.ndarray, second: np.ndarray, rhs: np.ndarray) -> np.ndarray:
        det = first[:, 0] * second[:, 1] - first[:, 1] * second[:, 0]
        return np.column_stack([rhs[:, 0] * second[:, 1] - rhs[:, 1] * second[:, 0], first[:, 0] * rhs[:, 1] - first[:, 1] * rhs[:, 0]]) / det[:, None]

    enough = max(1e-12, ROUND_OFF_FACTOR * round_off)  # the error after such a step is its square
    found = np.zeros(n * nq, dtype=bool)
    left = np.arange(n * nq)
    with np.errstate(all="ignore"):  # a point that is not found becomes nan or runs away
        at = solve(poly[1, facet], poly[2, facet], goal) if start is None else np.array(start, dtype=np.float64).reshape(-1, 2)
        for _ in range(NEWTON_STEPS):
            mine, r, s = poly[:, facet[left]], at[left, :1], at[left, 1:]
            step = solve(*_slopes(mine, r, s), goal[left] - _positions(mine, r, s))
            at[left] += step
            done = np.abs(step).max(axis=1) <= enough
            found[left[done]] = True
            left = left[~done]
            if not left.size:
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
    area_dep: np.ndarray  # (n_dep_tris,) m^2
    curved_dep: np.ndarray  # (n_dep_tris,) the facet has curved edges
    curved_ind: np.ndarray  # (n_ind_tris,)
    pair_dep: np.ndarray  # (p,) position in dep.tris
    pair_ind: np.ndarray  # (p,) position in ind.tris
    share: np.ndarray  # (p,) area of the overlap as a share of the dependent facet
    distance: np.ndarray  # (p,) m: largest distance between the two facets over the overlap
    sine: np.ndarray  # (p,) sine of the angle between the two facets
    #: (p, 2) the point of the dependent facet, in its reference coordinates, that lies on the first corner of the other
    #: facet. With ``to_ind`` it says where a point lies on the other facet: exactly for a pair without curved edges,
    #: and as if the two facets were as flat as their tiles for a pair with curved edges.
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


@np.errstate(divide="ignore", invalid="ignore")  # a tile of a folded facet can have no area (a whole facet cannot: ``_check_areas``); the joint is refused after this
def _interface(mesh: Mesh, dep: _Side, ind: _Side, tolerance: float, divisions: int | None = None) -> _Interface:
    """Find the facets of ``ind`` under every facet of ``dep`` and cut them to it. ``divisions`` takes the place of
    ``CURVED_DIVISIONS``."""
    divisions = CURVED_DIVISIONS if divisions is None else divisions
    tiles_dep = _tiles(mesh, mesh.tris[dep.tris], divisions, RIM_HALVINGS)
    tiles_ind = _tiles(mesh, mesh.tris[ind.tris], divisions, RIM_HALVINGS)
    if tiles_dep.curved.any():
        tiles_dep = _finer_at_outline(mesh, mesh.tris[dep.tris], tiles_dep, _outline(mesh, mesh.tris[ind.tris], divisions, RIM_HALVINGS),
                                      2.0 * tolerance, divisions, RIM_HALVINGS)
    corner_dep, corner_ind = tiles_dep.corners, tiles_ind.corners
    origin_dep, g1, g2, normal_dep, area_dep = _frames(corner_dep)
    _, _, _, normal_ind, area_ind = _frames(corner_ind)
    true_area = _tile_areas(mesh, mesh.tris[dep.tris], tiles_dep, area_dep)
    facet_area = np.bincount(tiles_dep.facet, weights=true_area, minlength=dep.tris.size)
    facet_area_ind = np.bincount(tiles_ind.facet, weights=area_ind, minlength=ind.tris.size)
    part = true_area / facet_area[tiles_dep.facet]  # of a tile in its facet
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
        origin, to_other = ref[kept, 0], to_ind[kept]
        cut = np.flatnonzero(tiles_dep.curved[tiles_dep.facet[d[kept]]] | tiles_ind.curved[tiles_ind.facet[i[kept]]])
        if cut.size:
            # Between tiles the same two numbers are wanted in the reference coordinates of the two facets: there they
            # say where a point of the dependent facet lies on the other one if both were as flat as their tiles, which
            # is where the search for the true place starts (``_pieces``).
            mine, other = tiles_dep.ref[d[kept[cut]]], tiles_ind.ref[i[kept[cut]]]
            from_tile = np.stack([mine[:, 1] - mine[:, 0], mine[:, 2] - mine[:, 0]], axis=2)
            onto = np.stack([other[:, 1] - other[:, 0], other[:, 2] - other[:, 0]], axis=2) @ to_other[cut] @ np.linalg.inv(from_tile)
            origin, to_other = origin.copy(), to_other.copy()
            origin[cut] = mine[:, 0] + np.einsum("pij,pj->pi", from_tile, origin[cut]) - np.linalg.solve(onto, other[:, 0, :, None])[:, :, 0]
            to_other[cut] = onto
        parts.append((tiles_dep.facet[d[kept]], tiles_ind.facet[i[kept]], share[kept] * part[d[kept]], distance[kept], sine[kept],
                      origin, to_other, position[owner], corners))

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
    bulging, folded, bent_faces, bend = 0, 0, [], 0.0
    for side, pair, bent in ((geo.dep, geo.pair_dep, geo.curved_dep), (geo.ind, geo.pair_ind, geo.curved_ind)):
        lying = np.unique(pair[near])
        used = side.tris[lying]
        bulging += int((_mid_node_offsets(mesh.nodes, mesh.tris[used])[1] > OUT_OF_PLANE_TOL).any(axis=1).sum())
        folded += int((_least_stretch(mesh.nodes, mesh.tris[used[bent[lying]]]) < FOLD_MIN).sum())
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
    said = [f"the joint is not flat: {' and '.join(found)}"] if found else []
    if folded:
        said.append(f"{folded} facets have an edge that is curved so strongly that the facet is folded over or nearly so (somewhere "
                    f"its area per unit of reference area is below {FOLD_MIN:g} of its largest value)")
    if said:
        flat_only = ("this version ties flat faces only. Mesh the two bodies as one mesh at the joint (mesh.conformal_interfaces true), "
                     "which needs no tie")
        raise _refuse(
            "tie_curved_interface", f"{label}: {'; '.join(said)}",
            flat_only if found else "mesh the bodies finer at the joint, or with straight edges (mesh.curved false)",
            curved_facets=bulging, curved_faces=bent_faces, tilted_pairs=tilted, folded_facets=folded,
        )


def _check_areas(mesh: Mesh, label: str, sides: dict[str, _Side]) -> None:
    """Refuse a side with a facet whose corners lie on one line (``tie_facet_without_area``), wherever on the side it is: it has no
    normal, and a share of it is zero over zero. What is left of its height by the round-off of the coordinates is no height."""
    for name, side in sides.items():
        corners = mesh.nodes[mesh.tris[side.tris][:, :3]]
        longest = np.linalg.norm(corners - corners[:, [1, 2, 0]], axis=2).max(axis=1)
        height = 2.0 * mesh.tri_areas_normals(side.tris)[0]  # times the longest edge
        flat = np.flatnonzero(height <= ROUND_OFF_FACTOR * np.finfo(np.float64).eps * np.abs(corners).max(axis=(1, 2)) * longest)
        if flat.size:
            nodes = mesh.tris[side.tris[flat[0]], :3].tolist()
            raise _refuse(
                "tie_facet_without_area", f"{label}: {flat.size} facet(s) of side {name} have no area: their corners lie on one line or on each "
                f"other (the first one has the corner nodes {nodes})",
                "the mesh is broken there: mesh the bodies again, with a smaller element size at the joint", side=name, facets=int(flat.size),
                first_nodes=nodes)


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
    try:
        a, b = _side(mesh, faces_a), _side(mesh, faces_b)
    except MeshError as error:
        if error.code != "unknown_face" or error.hint:
            raise
        have = np.unique(mesh.tri_face).tolist()
        raise MeshError(error.message, code=error.code, details=dict(error.details),
                        hint=f"{label} must name faces of this mesh, which has the faces {have[:20]}"
                             + (f" and {len(have) - 20} more" if len(have) > 20 else "")) from None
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
    _check_areas(mesh, label, {"a": a, "b": b})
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
       not all: ``tie_partly_shared_nodes``. A facet of either side whose corners lie on one line: ``tie_facet_without_area``.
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


def _stretch(poly: np.ndarray, rs: np.ndarray) -> np.ndarray:
    """Area per unit of reference area at points ``rs`` (n, q, 2) of six-node triangles in space, given as
    ``_as_polynomials`` (6, n, 3): (n, q)."""
    a, b = _slopes(poly[:, :, None, :], rs[:, :, :1], rs[:, :, 1:])
    cross = (a[..., 1] * b[..., 2] - a[..., 2] * b[..., 1], a[..., 2] * b[..., 0] - a[..., 0] * b[..., 2],
             a[..., 0] * b[..., 1] - a[..., 1] * b[..., 0])
    return np.sqrt(cross[0] ** 2 + cross[1] ** 2 + cross[2] ** 2)


def _pieces(mesh: Mesh, geo: _Interface, degree: int):
    """Integration points on the overlaps within the tolerance, some triangles of them at a time: their pair (f,),
    reference coordinates on the dependent facet (f, q, 2) and on the other facet (f, q, 2), and weight times area in m^2
    (f, q). The rule is exact to ``degree`` on a piece with straight edges. Where an edge is curved it is at least the
    rule of degree 4; the pieces are small there, and a rule of degree 8 was measured to change no weight."""
    for curved in (False, True):
        fans = np.flatnonzero((geo.near & (geo.curved == curved))[geo.fan_pair])
        points, weights = tri_rule_degree(max(degree, 4) if curved else degree)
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
            poly = _as_polynomials(mesh.nodes[tri_dep])
            where = _positions(poly[:, :, None, :], on_dep[:, :, :1], on_dep[:, :, 1:])
            flat = np.einsum("fij,fqj->fqi", geo.to_ind[pair], on_dep - geo.origin[pair][:, None, :])  # between the tiles
            on_ind, found = _on_curved(mesh.nodes[tri_ind], where, *_corner_axes(mesh.nodes, tri_dep), geo.round_off, flat)
            if not found.all():
                raise _refuse(
                    "tie_curved_interface", "a bonded contact has facets whose edges are curved so strongly that points of the joint cannot be "
                    "found on them", "mesh the bodies finer at the joint, or with straight edges (mesh.curved false)",
                    faces=list(geo.ind.faces),
                )
            yield pair, on_dep, on_ind, weights[None, :] * _signed_twice_area(corners)[:, None] * _stretch(poly, on_dep)


def _lumped_areas(mesh: Mesh, geo: _Interface) -> np.ndarray:
    """Integral of the modified function of every node of the dependent side over that side (m^2); adds up to its area."""
    tris = mesh.tris[geo.dep.tris]
    integrals = geo.area_dep[:, None] * (TRI6_MODIFY @ _TRI6_INTEGRALS)[None, :]
    bent = np.flatnonzero(geo.curved_dep)
    if bent.size:
        points, weights = tri_rule_degree(4)
        measure = weights[None, :] * _stretch(_as_polynomials(mesh.nodes[tris[bent]]), np.broadcast_to(points, (bent.size, *points.shape)))
        integrals[bent] = measure @ tri6_modified(points)
    return np.bincount(np.searchsorted(geo.dep.nodes, tris).ravel(), weights=integrals.ravel(), minlength=geo.dep.nodes.size)


def _own_facets(geo: _Interface) -> np.ndarray:
    """The dependent facets for which ``TRI6_DUAL`` does not hold, because they are covered in part only or an edge on
    either side is curved (a mask)."""
    own = np.abs(geo.cover - 1.0) > max(1e-12, ROUND_OFF_FACTOR * geo.round_off)
    own[geo.pair_dep[geo.near & geo.curved]] = True
    return own


def _own_duals(mass: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """What takes the place of ``_DUAL_FROM_SHAPE`` on facets whose shape functions have the mass matrices ``mass``
    (k, 6, 6) over the part of them that is tied, and the condition numbers (k,) of the mass matrices of their modified
    functions. The mass matrices come from the points the mortar integrals use, so a linear field is reproduced to
    round-off whatever the rule misses."""
    modified = TRI6_MODIFY @ mass @ TRI6_MODIFY.T
    integrals = modified.sum(axis=2)  # the modified functions add up to 1
    duals = np.swapaxes(np.linalg.solve(modified, integrals[:, :, None] * np.eye(6)), 1, 2) @ TRI6_MODIFY
    return duals, np.linalg.cond(modified) if len(modified) else np.zeros(0)


def _summed(blocks: np.ndarray, index: np.ndarray, count: int) -> np.ndarray:
    """The sums of the blocks (f, a, b) that share an index: (count, a, b)."""
    size = blocks.shape[1] * blocks.shape[2]
    slot = (index[:, None] * size + np.arange(size)[None, :]).ravel()
    return np.bincount(slot, weights=blocks.ravel(), minlength=count * size).reshape(count, *blocks.shape[1:])


def _scattered(blocks: np.ndarray, rows: np.ndarray, columns: np.ndarray, shape: tuple[int, int]) -> sp.csr_array:
    """Blocks (f, 6, 6) as one matrix: block ``f`` goes to the rows ``rows[f]`` (6,) and the columns ``columns[f]`` (6,)."""
    return sp.csr_array((blocks.ravel(), (np.broadcast_to(rows[:, :, None], blocks.shape).ravel(),
                                          np.broadcast_to(columns[:, None, :], blocks.shape).ravel())), shape=shape)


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
    and ``shift`` the position of the node minus the weighted position of the nodes it follows. Where an edge of the
    joint is curved, the weights and the areas carry the small error of its cutting (see the module text); the rows
    still add up to 1 and reproduce every linear field. ``NotSupportedError``: ``tie_partial_overlap`` when a
    dependent facet is not covered to ``COVER_FLOOR``; ``tie_bad_weights`` when an integral of a dual function is not
    positive, a weight is above ``WEIGHT_MAX``, or the mass matrix of a facet has a condition number above
    ``CONDITION_MAX``.
    """
    geo = _geometry(plan, "mortar")
    label = f"bonded contact {plan.index}"
    if geo.least_cover < COVER_FLOOR:  # the limit was raised after the plan was made
        other = "b" if plan.dependent == "a" else "a"
        raise _partial(label, plan.dependent, other, geo.least_cover, TieOptions(prefix=plan.prefix), forced=False)
    tri_dep, tri_ind = mesh.tris[geo.dep.tris], mesh.tris[geo.ind.tris]
    local = np.searchsorted(geo.dep.nodes, tri_dep)
    n_dep, n_ind = int(geo.dep.nodes.size), max(int(len(tri_ind)), 1)
    # A facet with dual functions of its own needs its mass matrix before they can be made. So that the joint is still
    # integrated only once, its integrals are taken with the shape functions of both sides, one block for every facet of
    # the other side it lies on, and the dual functions are put in afterwards: they are sums of the shape functions.
    own = _own_facets(geo)
    position = np.where(own, np.cumsum(own) - 1, -1)
    lying = np.flatnonzero(geo.near & own[geo.pair_dep])
    couples, where = np.unique(geo.pair_dep[lying] * n_ind + geo.pair_ind[lying], return_inverse=True)
    couple = np.full(geo.pair_dep.size, -1, dtype=np.int64)  # of a pair, when its dependent facet is such a facet
    couple[lying] = where
    cross, mass = np.zeros((couples.size, 6, 6)), np.zeros((int(own.sum()), 6, 6))
    mortar = sp.csr_array((n_dep, mesh.n_nodes))
    for pair, on_dep, on_ind, measure in _pieces(mesh, geo, 4):  # dual function times shape function: degree 4 on every piece
        n, nq = measure.shape
        shape = tri6_shape(on_ind.reshape(-1, 2)).reshape(n, nq, 6)
        which = couple[pair]
        plain, special = np.flatnonzero(which < 0), np.flatnonzero(which >= 0)
        if plain.size:
            dual = tri6_dual(on_dep[plain].reshape(-1, 2)).reshape(plain.size, nq, 6)
            block = np.einsum("fq,fqi,fqk->fik", measure[plain], dual, shape[plain])
            mortar = mortar + _scattered(block, local[geo.pair_dep[pair[plain]]], tri_ind[geo.pair_ind[pair[plain]]], mortar.shape)
        if special.size:
            mine = tri6_shape(on_dep[special].reshape(-1, 2)).reshape(special.size, nq, 6)
            weighted = measure[special][:, :, None] * mine
            cross += _summed(np.einsum("fqi,fqk->fik", weighted, shape[special]), which[special], couples.size)
            mass += _summed(np.einsum("fqi,fqj->fij", weighted, mine), position[geo.pair_dep[pair[special]]], len(mass))
    worst_condition = 0.0
    if couples.size:
        mass[geo.cover[own] <= 0.0] = np.eye(6)  # no part of the facet is integrated, so its matrix is never used
        own_duals, condition = _own_duals(mass)
        worst_condition = float(condition.max())
        facet = couples // n_ind
        mortar = mortar + _scattered(own_duals[position[facet]] @ cross, local[facet], tri_ind[couples % n_ind], mortar.shape)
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
    if worst_condition > CONDITION_MAX:
        raise bad(f"on the part of a facet of side {plan.dependent} that lies on the other side, its functions can hardly be told "
                  f"apart (their mass matrix has the condition number {worst_condition:.3g}, limit {CONDITION_MAX:g}), so its weights "
                  "are not reliable", condition=worst_condition)
    shift = mesh.nodes[geo.dep.nodes] - weights @ mesh.nodes
    return NodeRelation(mesh.n_nodes, geo.dep.nodes, weights, dual_area, shift, nodal_from_area_basis=nodal)


def collocation_weights(mesh: Mesh, plan: TiePlan) -> NodeRelation:
    """The relation of one tie by collocation, the way of CalculiX ``*TIE``: every tied node takes the six shape-function
    values of the point where it sits on the other side.

    Only the nodes that lie on the other side within the position tolerance follow (``plan.nodes``). ``area`` is
    each node's own share of the dependent side, ``shift`` the position of the node minus that of its point. On
    meshes that do not match, a uniform pressure is not handed over exactly: see ``TieReport.transfer_defect``.
    ``nodal_from_area_basis`` is given when every node of the side is tied. Otherwise it is None: the areas are then
    those of a part of the functions. ``fea.fem.mpc.joint_conductance`` refuses both kinds by name: the second for the
    missing basis, the first because the weights do not hand a uniform flux over (``exact_transfer`` is False).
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
    return NodeRelation(mesh.n_nodes, points.nodes, weights, area, shift, nodal_from_area_basis=nodal, exact_transfer=False)


def tie_relation(mesh: Mesh, plan: TiePlan) -> NodeRelation:
    """The relation of one tie, by the method of its plan (``mortar_weights`` or ``collocation_weights``)."""
    _geometry(plan)  # a plan that builds nothing is refused by name
    return mortar_weights(mesh, plan) if plan.method == "mortar" else collocation_weights(mesh, plan)


# -------------------------------------------------------------------------------------------- pairing
@dataclass(frozen=True, eq=False)
class TiePairing:
    """Where the two sides of one joint lie on each other, as integration points (``tie_pairing`` makes it).

    Nothing in it depends on what is tied: an integral over the joint of any product of a field of one side and a field
    of the other is the sum over the points of ``weight`` times the two values. The value of a field with the nodal
    values ``u`` at point ``k`` of the dependent side is
    ``fea.fem.shape.tri6_shape(at_dependent[k:k + 1])[0] @ u[mesh.tris[facet_dependent[k]]]``, and likewise on the
    other side. The two points of a pair are the same place seen from either side: they differ by the gap between the
    faces, along the normal of the dependent facet.
    """

    index: int  # position of the contact in study.contacts
    dependent: str  # "a" | "b": the side the plan made dependent
    tris_dependent: np.ndarray  # (nd,) rows of mesh.tris: the facets of the dependent side
    tris_independent: np.ndarray  # (ni,) rows of mesh.tris: the facets of the other side
    facet_dependent: np.ndarray  # (n,) row of mesh.tris of the dependent facet each point lies on
    at_dependent: np.ndarray  # (n, 2) reference coordinates of the point on that facet
    facet_independent: np.ndarray  # (n,) row of mesh.tris of the facet of the other side under the point
    at_independent: np.ndarray  # (n, 2) reference coordinates of the point on that facet
    weight: np.ndarray  # (n,) m^2, on the dependent side; adds up to the area where the two sides lie on each other
    cover_dependent: np.ndarray  # (nd,) share of each dependent facet that lies on the other side
    cover_independent: np.ndarray  # (ni,) share of each facet of the other side that the dependent side lies on


def _facet_areas(mesh: Mesh, tris: np.ndarray, curved: np.ndarray) -> np.ndarray:
    """Areas (m^2) of facets given as rows of ``mesh.tris``, with the true shape of those that have curved edges."""
    area = mesh.tri_areas_normals(tris)[0].copy()
    if curved.any():
        points, weights = tri_rule_degree(4)  # the area per unit of reference area has the degree 2
        poly = _as_polynomials(mesh.nodes[mesh.tris[tris[curved]]])
        area[curved] = _stretch(poly, np.broadcast_to(points, (int(curved.sum()), *points.shape))) @ weights
    return area


def tie_pairing(mesh: Mesh, plan: TiePlan, degree: int = 4) -> TiePairing:
    """The integration points of the joint of one plan, with the facet and the reference coordinates on both sides and
    the weight in m^2 of each, and the covered share of every facet of both sides.

    The points lie on the parts where a facet of one side lies on a facet of the other within the position tolerance
    of the plan. Where all edges are straight these parts are found exactly, and the rule on each is exact for
    polynomials up to ``degree`` (1 to 8) in the reference coordinates of either side; so ``degree`` 4 integrates the
    product of two fields of the elements exactly. The weights are areas on the dependent side; the two sides are
    parallel within ``FACET_ANGLE_TOL``, so the areas on the other side are the same within 0.13 %. The plan may be
    one for mortar or for collocation: the pairing is the same. A plan whose two sides share their nodes has no
    pairing (``InputError``, ``bad_tie_plan``).

    Where an edge is curved, the parts are found with flat tiles (see the module text) and the rule has the degree 4
    at least. The two points of a pair are still the same place to round-off, and the weights add up to the common
    area within 2e-5 of it at rims of 8 and 12 edges. But the facets of the other side are told apart by their tiles,
    so beside an edge between two of them a point can be counted for the neighbour: its coordinates then lie outside
    the reference triangle, by up to 4e-3 at a rim of 8 edges and 6e-4 at one of 12, and the functions of that facet
    are meant as they continue there. Giving each such point to the facet it lies on was measured to change the mortar
    weights by 1e-5 at rims of 8 and 12 edges and by 5e-7 at 16 and 24, less than what the outline of the tiles costs. The
    covered shares are not touched by this and are right to 2e-4.
    """
    geo = _geometry(plan)
    if not isinstance(degree, (int, np.integer)) or isinstance(degree, bool) or not 1 <= degree <= 8:
        raise InputError(f"the degree of the integration rule of a pairing must be a whole number from 1 to 8, got {degree!r}",
                         code="bad_tie_degree", hint="degree 4 integrates the product of two fields of the elements exactly")
    parts = [(np.zeros(0, dtype=np.int64), np.zeros((0, 2)), np.zeros((0, 2)), np.zeros(0))]
    for pair, on_dep, on_ind, measure in _pieces(mesh, geo, int(degree)):
        parts.append((np.repeat(pair, measure.shape[1]), on_dep.reshape(-1, 2), on_ind.reshape(-1, 2), measure.ravel()))
    pair, at_dep, at_ind, weight = (np.concatenate([part[k] for part in parts]) for k in range(4))
    facet_dep, facet_ind = geo.pair_dep[pair], geo.pair_ind[pair]
    if geo.curved[geo.near].any():
        # the shares of the plan are nearer to the truth than those of its flat pieces, and
        # points counted for a neighbour (see above) would spoil the shares of the other side: they are found as those
        # of the dependent side are in a plan, with the two sides the other way round
        cover_dep, cover_ind = geo.cover.copy(), _interface(mesh, geo.ind, geo.dep, geo.tolerance).cover
    else:
        cover_dep = np.bincount(facet_dep, weights=weight, minlength=geo.dep.tris.size) / _facet_areas(mesh, geo.dep.tris, geo.curved_dep)
        cover_ind = np.bincount(facet_ind, weights=weight, minlength=geo.ind.tris.size) / _facet_areas(mesh, geo.ind.tris, geo.curved_ind)
    return TiePairing(
        index=plan.index, dependent=plan.dependent, tris_dependent=geo.dep.tris.copy(), tris_independent=geo.ind.tris.copy(),
        facet_dependent=geo.dep.tris[facet_dep], at_dependent=at_dep, facet_independent=geo.ind.tris[facet_ind], at_independent=at_ind,
        weight=weight, cover_dependent=cover_dep, cover_independent=cover_ind,
    )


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
    #: largest error of a nodal force on the other side, as a share of the largest nodal force there. For mortar it is
    #: round-off where all edges are straight. Where an edge is curved the integrals of the weights are not exact, and
    #: this is an estimate of what that costs, from a second, coarser integration of the joint (see ``tie_report``): 1e-7
    #: to 5e-4 on round rims of 8 edges and more. It is no bound: it was as low as 0.47 of the true error on joints whose
    #: outlines cross curved facets and whose true error is 1e-5 or less.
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
    """Measure one tie: the gap its nodes bridge, its weights, and how well it hands a uniform pressure over.

    The last is ``transfer_defect``. For collocation, and for mortar on a joint whose edges are all straight, it is
    measured with the integrals of the joint as they are. Mortar weights on a joint with a curved edge are measured
    with a second integration of the joint that uses half the divisions, and what it shows is given as it is. That is an
    estimate and no bound: it is at least the error of the weights' own integration only when halving the divisions at
    least doubles the error. Where the error falls with the square of the divisions it is about three times too large, with
    the fourth power fifteen times. Measured against independent calculations: 2.4 to 17 times the true error on round
    faces, bosses and holes with 8 to 40 edges around; 1.07 to 10 times with one mid-side node inside the joint a tenth of
    its edge off the middle; 0.47 to 31 times on joints whose outlines cross facets or whose inner edges are bent. Where it
    was below the true error, that error was 1e-5 or less.
    """
    geo = _geometry(plan)
    weights = relation.weights
    per_row = np.diff(weights.indptr)
    shift = relation.shift
    max_shift = float(np.linalg.norm(shift, axis=1).max(initial=0.0))
    spread = float(np.linalg.norm(shift.max(axis=0) - shift.min(axis=0))) if shift.size else 0.0

    # a unit pressure on the part where the two sides lie on each other, as nodal forces of each side: those of the
    # dependent side are handed over by the weights
    measured = geo
    if plan.method == "mortar" and CURVED_DIVISIONS > 1 and bool(geo.curved[geo.near].any()):
        # Mortar weights are made of these very integrals, so the pieces they were made with would show round-off
        # however wrong they are. Where an edge is curved the pieces are not exact, so the joint is cut a second time
        # with half the divisions.
        measured = _interface(mesh, geo.dep, geo.ind, geo.tolerance, CURVED_DIVISIONS // 2)
    load, direct = np.zeros(mesh.n_nodes), np.zeros(mesh.n_nodes)
    tri_dep, tri_ind = mesh.tris[geo.dep.tris], mesh.tris[geo.ind.tris]
    for pair, on_dep, on_ind, measure in _pieces(mesh, measured, 2):
        for total, tris, at in ((load, tri_dep[measured.pair_dep[pair]], on_dep), (direct, tri_ind[measured.pair_ind[pair]], on_ind)):
            forces = np.einsum("fq,fqk->fk", measure, tri6_shape(at.reshape(-1, 2)).reshape(*measure.shape, 6))
            total += np.bincount(tris.ravel(), weights=forces.ravel(), minlength=mesh.n_nodes)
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
    if plan.edge > 0.0 and max_shift > SHIFT_NOTE * plan.edge * (1.0 + TOLERANCE_SLACK):
        notes.append(f"the tied nodes lie up to {max_shift:.3g} m from the places they follow ({100.0 * max_shift / plan.edge:.6g} % of the "
                     f"element edge, more than {100.0 * SHIFT_NOTE:g} %): the gap is bridged as it is and no node is moved, so a force along the joint "
                     "leaves a moment of that force times the gap that no support carries")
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
    normals: tuple[np.ndarray, ...] = ()  # per tie (n_dep, 3): unit normal of the dependent side at each node that follows


_kept: weakref.WeakKeyDictionary[Mesh, OrderedDict[tuple, _Ties | TieProblem]] = weakref.WeakKeyDictionary()
_kept_lock = threading.Lock()


def _limits() -> tuple[float, ...]:
    """Every limit of this module that decides whether and how a tie is built."""
    return (COVER_MIN, COVER_FLOOR, WEIGHT_MAX, CONDITION_MAX, MID_NODE_TOL, OUT_OF_PLANE_TOL, FACE_NORMAL_TOL, FACET_ANGLE_TOL, INSIDE_TOL,
            POSITION_TOLERANCE_FACTOR, TOLERANCE_SLACK, ROUND_OFF_FACTOR, SHIFT_SPREAD_TOL, SHIFT_NOTE, CURVED_DIVISIONS,
            RIM_HALVINGS, SLIGHT_CURVE, FOLD_MIN, NEWTON_STEPS, MESH_TIE_TOL, AREA_TIE_TOL)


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
    return _Ties(relations, tuple(tie_report(mesh, plan, relation) for plan, relation in zip(plans, relations, strict=True)),
                 tuple(_node_normals(mesh, plan) for plan in plans))


def _node_normals(mesh: Mesh, plan: TiePlan) -> np.ndarray:
    """Unit normal of the dependent side at each node that follows (the mean of its facets, weighted by area), read-only."""
    side = _geometry(plan).dep
    area, normal = mesh.tri_areas_normals(side.tris)
    out = np.zeros((side.nodes.size, 3))
    np.add.at(out, np.searchsorted(side.nodes, mesh.tris[side.tris]), (area[:, None] * normal)[:, None, :])
    out = out[np.searchsorted(side.nodes, plan.nodes)]
    out /= np.maximum(np.linalg.norm(out, axis=1), np.finfo(np.float64).tiny)[:, None]
    out.flags.writeable = False
    return out


def _with_held_nodes(tied: TiedConstraints, normals: tuple[np.ndarray, ...]) -> tuple[TieReport, ...]:
    """The reports of a tied map, each with a note when supports hold nodes that should follow across the joint.

    A support that holds such a node only along the joint, as a sliding support on a side face does, takes nothing of a
    pressure that crosses the joint, and it is not named. The limit between the two is ``FACET_ANGLE_TOL``.
    """
    out = []
    for relation, report, normal in zip(tied.ties, tied.reports, normals, strict=True):
        across = np.zeros((tied.n_dof // 3, 3))
        across[relation.dependent] = normal
        follows = tied.F_d @ (tied.F_d.T @ across.ravel())  # the part of the normal in the directions the tie still has
        held = int((np.linalg.norm(across - follows.reshape(-1, 3), axis=1) > FACET_ANGLE_TOL).sum())
        if held:
            report = replace(report, notes=(*report.notes, (
                f"{held} of the {relation.n_dependent} nodes that follow in bonded contact {report.index} are held across the joint by a "
                "support: there the support wins over the tie and takes the force the node would hand on. Where the joint carries a "
                "load, the stress beside those nodes is not exact, and a finer mesh does not cure it at the held edge (measured on a "
                "uniform stress: 0.1 % off when the finer side follows, 11 % when the coarser side does)")))
        out.append(report)
    return tuple(out)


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


def _without_sliding(study: StudySpec) -> StudySpec:
    """The study with its bonded contacts alone, for what must not take the two sides of a sliding contact as one rigid piece. The
    numbers of the contacts are lost: what names a contact takes the whole study."""
    return study.model_copy(update={"contacts": [contact for contact in study.contacts if contact.kind == "bonded"]})


def _refuse_thermal(mesh: Mesh, study: StudySpec) -> None:
    for index, contact in enumerate(study.contacts):
        if contact.kind == "bonded" and not isinstance(_sides(mesh, index, contact), TiePlan):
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


def _judge(study: StudySpec, mesh: Mesh | None, given_temperature: bool, sliding_elsewhere: bool = False) -> _Ties | TieProblem:
    """The ties of a study, or why it cannot have them: the one rule behind ``unsupported`` and ``build_tied_constraints``."""
    try:
        opts = tie_options(study, option_prefix(study))
        if not sliding_elsewhere:
            _refuse_sliding(study)
        if mesh is None or not study.contacts:
            return _Ties()
        study_type = StudyType(study.type)
        if study_type in THERMAL_TYPES and not (study_type is StudyType.THERMAL_STRESS and given_temperature):
            _refuse_thermal(mesh, study)
        ties = _ties(mesh, study, opts)
        _refuse_uneven_gaps(mesh, _without_sliding(study) if sliding_elsewhere else study, ties)
        return ties
    except FeaError as error:
        return TieProblem.of(error)


def unsupported(study: StudySpec, mesh: Mesh | None, *, given_temperature: bool = False,
                sliding_elsewhere: bool = False) -> TieProblem | None:
    """Why the contacts of a resolved study cannot be solved as ties, or None when nothing stands in the way.

    The answer has the ``code``, the ``reason`` and the ``hint`` of the error that ``build_tied_constraints`` raises
    for the same study and mesh. One case is judged here only: a thermal_stress study that solves its own
    temperatures needs the heat solver to cross the joint, which it cannot (``thermal_tie_not_supported``), while the
    mechanical map alone can be built. ``given_temperature`` says that the temperatures are passed in; a study with
    ``temperature_from`` counts as such. Supports that are wrong by themselves, or that leave a rigid-body motion
    free, are not judged here. Without a mesh only the options and the kinds of contact are.

    ``sliding_elsewhere`` says that the caller solves the contacts that are not bonded itself (``fea.nonlinear.contact``): they are
    then left out in place of refused. The bonded contacts keep their numbers.
    """
    found = _judge(study, mesh, given_temperature or study.temperature_from is not None, sliding_elsewhere)
    return found if isinstance(found, TieProblem) else None


def build_tied_constraints(
    mesh: Mesh, study: StudySpec, *, time: float | None = None, require_restraint: bool | None = None, sliding_elsewhere: bool = False
) -> Constraints:
    """The constraints of a resolved study: its supports and its ties as one map.

    The arguments are those of ``build_constraints``. When no contact needs a tie, its result is returned as it is
    (a plain ``Constraints``). Otherwise the result is a ``fea.fem.mpc.TiedConstraints``: a support on a node that
    follows wins in the directions it holds, and the rigid-body motions left free are counted with the ties in place,
    so a body that only a tie holds is held. The report of a tie says how many of its nodes a support holds across the
    joint. A free motion raises ``InputError`` (``unconstrained``) under the same
    conditions as in ``build_constraints``. A contact that cannot be tied raises what ``unsupported`` answers.

    With ``sliding_elsewhere`` the contacts that are not bonded are left out and hold nothing: the free motions are those of
    the supports and the ties alone, so a body that such a contact holds counts as loose (pass ``require_restraint=False`` then).
    """
    ties = _judge(study, mesh, True, sliding_elsewhere)
    if isinstance(ties, TieProblem):
        raise ties.error()
    if sliding_elsewhere:
        study = _without_sliding(study)
    if not ties.relations:
        return build_constraints(mesh, study, time=time, require_restraint=require_restraint)
    supports = build_constraints(mesh, study, time=time, require_restraint=False)
    tied = compose(supports, ties.relations, mesh=mesh, reports=ties.reports)
    tied.reports = _with_held_nodes(tied, ties.normals)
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
