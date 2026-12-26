"""Contact between separate meshes for the Newton driver, with and without friction: a finite contact stiffness at the points of a joint.

What it means. The two sides may touch, press on each other and part; they cannot pull, and without friction no shear passes between them.
Points lie on the side that *follows* and are measured against the other side. The gap ``g`` of a point is its distance from
the other side along the other side's normal: positive is open, negative is overlap. The pressure is ``p = K max(0, -g)``
with one stiffness ``K`` (Pa/m) for the whole contact, a number of the method and not a property of the parts. Gaps and
overlaps are taken as meshed: nothing is moved at the start, and a starting overlap presses in full from the first increment.

The points. Every facet of the following side is cut to the facets of the other side within the ``reach`` (the cutting of
``fea.fem.ties``, on facets with straight edges), and every piece gets a rule of degree 4. The cutting is what makes a
uniform pressure pass between meshes that do not match. The place of a point on the other side is the closest point of the
true curved facet. It is found once, on the undeformed mesh, and stays (*small sliding*): the slip is measured after every
increment, and the run stops by name when it passes the limit.

Small deformation (``linear_elastic``, ``j2_small``): the normal is fixed. With ``G`` the row of dg/du,

    g = g0 + G u,      f = - sum w p G^T,      Kc = sum_closed w K G^T G.

Large deformation: the normal turns with the other facet. With ``d`` the vector from the other side to the point, ``a1`` and
``a2`` the slopes of the other facet and ``c = a1 x a2``,

    g = d . c / |c|,      f = - sum w p g'^T,      Kc = sum_closed w (K g'^T g' - p g'').

All of the second derivative is kept, so the matrix is symmetric. The weights ``w`` are areas of the undeformed surface:
the ``p`` of the law is a force per undeformed area. What is reported is the force per present area.

A point is closed when ``-K g > 0``. Without friction there is no other set and no history: the state is a function of the displacement.

**Friction** (Coulomb, one coefficient ``mu`` per contact). With ``s`` the two components of the slide of a point along two unit
vectors in the other face (with large deformation they turn with that face), a closed point sticks through a spring ``Kt`` (Pa/m)
up to the limit ``mu p`` of its own pressure of the same moment, and slides at it:

    e = e_n + phi (s - s_n),   tau = Kt e  while Kt |e| <= mu p,   else  tau = mu p e / |e|,      f = sum w tau_i s_i'.

``e_n``, ``s_n`` are the elastic slip and the slide at the start of the increment (``FrictionState``); ``phi`` is 1, or for a point
that closes in this increment the share of the movement after the touch. An open point forgets its elastic slip. The answer depends
on the order of the loads. ``Kt`` is a number of the method like ``K``, and equal to it unless an option says otherwise: a
sticking joint gives by ``tau / Kt``. The state is kept by the driver. Nothing here writes it: ``evaluate`` is a function of its
arguments, and ``advance`` returns the state after an increment that was accepted. The matrix with friction is the full derivative and not
symmetric, because the limit follows the pressure. There is one coefficient: none that depends on pressure, speed or
temperature, no other one for sliding than for sticking, none that depends on the direction, and no rolling friction. A coefficient of 0
is a contact without friction, bit for bit.

**Sliding away.** ``sliding_share`` is the share of the friction limit that the loads use on the motions which friction alone holds;
above 1 no equilibrium exists with those pressures. It takes what an open contact would hold as held; ``share_beside_open`` does not.
``judge_stop`` tells a run that stopped because a body slides from one that
stopped for another reason.

**The first touch.** A body that only contact holds has a singular tangent while its points are open. In the linear solve,
and nowhere else, points close to touching are then treated as closed (``ContactEvaluation.closing_force``). A rank test
switches this on: the supports and the points closed now leave a rigid motion free. The residual never contains these
points, so a converged answer does not depend on them. With friction a closed point counts as holding along the face too,
whether it slides or not: a body that slides has not lost contact.

**One pattern.** ``ContactLink`` puts the contact matrix and the tangent into one sparsity pattern, the union over all pairs of
facets that could touch. It is made once, so the linear solver keeps its analysis while points open and close.

``plan_contacts`` judges the contacts of a study and raises nothing: a plan carries its problem. ``ContactSet`` raises it. A frictional
contact is refused by name (``contact_friction``) unless the caller says ``friction=True``: that caller keeps the state of the contact.
"""

from __future__ import annotations

import dataclasses
import hashlib
import itertools
import logging
import math
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from functools import cached_property
from typing import Any

import numpy as np
import scipy.sparse as sp
from scipy.optimize import nnls

from fea.core.errors import ConvergenceError, FeaError, InputError, NotSupportedError
from fea.core.materials import Material
from fea.core.mesh import Mesh
from fea.core.study import StudySpec, StudyType
from fea.fem import ties
from fea.fem.constraints import _describe_motions, _null_space, _rigid_pieces
from fea.fem.mpc import _NO_CONTACTS, RELATION_MOTION_TOL, _row_space
from fea.fem.shape import tri6_grad, tri6_shape
from fea.fem.ties import TieProblem as ContactProblem
from fea.nonlinear.frame import NodalFrame, supports_from_constraints
from fea.nonlinear.reduction import Reduction, _checked_entries, _find, _keys, _ones, _sorted, make_reduction

log = logging.getLogger(__name__)

#: The contact stiffness is this many times the softer Young's modulus over the edge length of the contact mesh.
STIFFNESS_FACTOR = 10.0
#: Largest slide of a closed point over the shortest edge of the two facets that meet there. Measured at this slide: up to 3.5 % of
#: the pressure on the stress beside the contact with small deformation, up to 1.7 % with large.
SLIP_LIMIT = 0.03
#: A result with more slide than this should carry a warning.
SLIP_WARN = 0.01
#: The slip limit cannot be raised above this (measured there: a third of the pressure).
SLIP_LIMIT_MAX = 0.3
#: A point that started farther away than this share of the reach must not close: its neighbours beyond the reach have no pair.
REACH_SHARE = 0.9
#: First touch: points this close to the smallest gap of their contact, over the edge length, help to close it.
CLOSING_BAND = 3.0e-3
#: First touch: a rigid motion is free when the closed points resist it by less than this share of the largest resistance.
CLOSING_RANK_TOL = 1.0e-8
#: Before the run: a rigid motion that all points together resist by less than this is free. The number is the root mean square of
#: the normal motion of the points for a unit motion of the body. Measured on concentric rings: 8e-5 for a turn about the axis,
#: which nothing resists, against 4e-2 for the weakest motion that is held.
FREE_MOTION_TOL = 1.0e-3
#: Degree of the rule on every piece of the overlap.
RULE_DEGREE = 4
#: The edge length of the contact mesh is this quantile over the facets that have a pair.
EDGE_QUANTILE = 0.1
#: A node reports a pressure when points cover at least this share of the area it stands for.
COVER_SHARE = 1.0e-2
#: Rounding of the place of a point before it goes into a mark (as ``restart.TIE_WEIGHT_STEP``).
PLACE_STEP = 2.0**-20
#: The stick stiffness is this many times the contact stiffness.
STICK_RATIO = 1.0
#: A point slides when its shear exceeds the limit by more than this share of it. A point that ended on the limit then starts the next
#: increment as sticking, which is what makes a reversal right.
LIMIT_TOL = 1.0e-9
#: A stopped run whose loads use this share of what friction can hold is one whose body slides away (``contact_slides``).
SLIDING_SHARE = 0.995
#: ``share_bounds``: steps, and the distance of its two bounds that it aims at. It is reached in 97 of 100 hard cases and is no promise: the
#: bound from above is what the limits are judged by. A distance above ``SHARE_UNSURE`` is said in the log.
SHARE_STEPS = 200
SHARE_GAP = 1.0e-7
SHARE_UNSURE = 1.0e-3
#: A motion closes or opens a contact when its points move across the faces by more than this share of the largest movement of any point. It
#: is also the share below which ``_Pieces.describe_one`` leaves a part of a motion out, so what is in the way can be read from the words.
IN_THE_WAY = 0.02
#: The motions away from pressing faces are looked at for at most this many choices of faces to leave.
FACES_LEFT = 32
#: The loads are balanced by pressures and friction at the points when less than this share of them is left.
BALANCE_TOL = 1.0e-6
#: With this coefficient in place of those of the study friction holds whatever pressure can hold.
BALANCE_COEFFICIENT = 1.0e3
#: Columns that ``balance_rest`` may take before it gives the rest it has reached.
BALANCE_STEPS = 400
#: Points whose element matrices are made at a time.
CHUNK_POINTS = 4096
FOLLOWING_CHOICES = ("auto", "a", "b")
#: Study types whose contacts this module takes.
CONTACT_TYPES = (StudyType.NONLINEAR_STATIC, StudyType.QUASI_STATIC)

# codes of the refusals
FRICTION = "contact_friction"
GENERAL = "contact_general"
SELF = "contact_self"
SAME_FACE = "contact_same_face"
RIGID_WALL = "contact_rigid_wall"
LINEAR_STUDY = "contact_linear_study"
ARC_LENGTH = "contact_arc_length"
SHARED_NODES = "contact_shared_nodes"
NO_FACING_AREA = "contact_no_facing_area"
FREE_MOTION = "contact_free_motion"
LOST = "contact_lost"
SLID = "contact_slid_too_far"
REACH = "contact_reach_too_small"
OPTION = "contact_option"
KINEMATICS = "contact_kinematics"
SLIDES = "contact_slides"
STATE_MISSING = "contact_state_missing"

__all__ = ["ContactEvaluation", "ContactLink", "ContactOptions", "ContactPlan", "ContactProblem", "ContactSet", "FreeMotions",
           "FrictionState", "StopJudgement", "arc_length_refusal", "balance_rest", "largest_share", "plan_contacts",
           "share_bounds"]


# ----------------------------------------------------------------------------------------------- options
def _bad_option(message: str, hint: str) -> InputError:
    return InputError(message, code=OPTION, hint=hint)


def _positive(name: str, value: Any) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float, np.integer, np.floating)) or not (math.isfinite(value) and value > 0.0):
        raise _bad_option(f"contact option '{name}' must be a number above 0, got {value!r}", f"give {name} a positive number, or leave it out")
    return float(value)


@dataclass(frozen=True)
class ContactOptions:
    """How the contacts of a run are made. ``None``: the value the text of the field names."""

    following: str = "auto"  # the side that carries the points: "a", "b", or "auto" (``fea.fem.ties.choose_dependent``)
    stiffness: float | None = None  # K in Pa/m; None: stiffness_factor times the softer Young's modulus over the edge length
    stiffness_factor: float = STIFFNESS_FACTOR
    reach: float | None = None  # largest starting gap that is paired, m; None: one mean edge of the following side
    slip_limit: float | None = None  # largest slide over the shortest edge; None: SLIP_LIMIT
    stick_stiffness: float | None = None  # Kt in Pa/m of the contacts with friction; None: stick_ratio times K
    stick_ratio: float = STICK_RATIO  # Kt over K

    def __post_init__(self) -> None:
        if self.following not in FOLLOWING_CHOICES:
            raise _bad_option(f"contact option 'following' is {self.following!r}", f"choices: {', '.join(FOLLOWING_CHOICES)}")
        for name in ("stiffness", "stiffness_factor", "reach", "slip_limit", "stick_stiffness", "stick_ratio"):
            value = getattr(self, name)
            if value is None and name not in ("stiffness_factor", "stick_ratio"):
                continue
            object.__setattr__(self, name, _positive(name, value))
        if self.slip_limit is not None and self.slip_limit > SLIP_LIMIT_MAX:
            raise _bad_option(f"contact option 'slip_limit' is {self.slip_limit:g}, and the largest that is taken is {SLIP_LIMIT_MAX:g}",
                              "each point keeps the place it had on the other side at the start, so a long slide gives wrong stresses; "
                              "run the study on CalculiX, or mesh the parts in their slid position")
        if self.stick_stiffness is not None and self.stick_ratio != STICK_RATIO:
            raise _bad_option("contact options 'stick_stiffness' and 'stick_ratio' both set the stick stiffness, and the first would win",
                              "give one of the two")

    @property
    def stick_given(self) -> bool:
        """Whether an option says how stiff a sticking joint is."""
        return self.stick_stiffness is not None or self.stick_ratio != STICK_RATIO

    @classmethod
    def of(cls, options: ContactOptions | Mapping[str, Any] | None) -> ContactOptions:
        """The options from themselves, from a mapping of field names, or the defaults."""
        if options is None:
            return cls()
        if isinstance(options, cls):
            return options
        names = [f.name for f in dataclasses.fields(cls)]
        unknown = sorted(set(options) - set(names))
        if unknown:
            raise _bad_option(f"unknown contact option(s): {', '.join(map(str, unknown))}", f"choices: {', '.join(names)}")
        return cls(**options)


# ----------------------------------------------------------------------------------------------- points
@dataclass(frozen=True, eq=False)
class _Points:
    """The integration points of one contact, sorted by the pair of facets they belong to."""

    weight: np.ndarray  # (n,) m^2 of the undeformed following side
    facet: np.ndarray  # (n,) row of the following facet in mesh.tris
    other: np.ndarray  # (n,) row of the facet on the other side
    at: np.ndarray  # (n, 2) reference coordinates on the following facet
    at_other: np.ndarray  # (n, 2) and on the other one
    normal: np.ndarray  # (n, 3) unit normal of the other side, outwards
    gap: np.ndarray  # (n,) m, at the start
    edge: float  # m, the edge length of the contact mesh
    not_found: int  # points whose closest place on a curved facet was not found: they keep the place on the straight facet


def _straightened(mesh: Mesh) -> Mesh:
    """The mesh with the mid-side nodes of its boundary facets in the middle of their edges, for the cutting alone."""
    nodes, tris = mesh.nodes.copy(), mesh.tris
    for middle, (a, b) in zip((3, 4, 5), ((0, 1), (1, 2), (2, 0)), strict=True):
        nodes[tris[:, middle]] = 0.5 * (mesh.nodes[tris[:, a]] + mesh.nodes[tris[:, b]])
    return dataclasses.replace(mesh, nodes=nodes, meta={})


def _second_derivatives() -> np.ndarray:
    """The second derivatives (6, 2, 2) of the six functions of a triangle, which are constant."""
    at, step = np.array([[0.25, 0.25]]), 0.25
    first = tri6_grad(at)[0]
    return np.stack([(tri6_grad(at + step * np.eye(2)[k])[0] - first) / step for k in range(2)], axis=2)


_CURVATURE = _second_derivatives()


def _closest(x: np.ndarray, target: np.ndarray, start: np.ndarray, steps: int = 30) -> tuple[np.ndarray, np.ndarray]:
    """The closest point on curved facets ``x`` (n, 6, 3) to ``target`` (n, 3), by Newton's method from ``start`` (n, 2).

    Returns the reference coordinates and whether each was found. A place a little outside its facet is taken as it is: the
    pieces are cut on straight facets, and the curved ones do not end on quite the same line."""
    at, active = start.copy(), np.arange(len(x))
    found = np.zeros(len(x), dtype=bool)
    curvature = np.einsum("abc,nai->nbci", _CURVATURE, x)
    for _ in range(steps):
        shape, slopes = tri6_shape(at[active]), tri6_grad(at[active])
        a = np.einsum("nab,nai->nbi", slopes, x[active])
        d = target[active] - np.einsum("na,nai->ni", shape, x[active])
        j = np.einsum("nbi,nci->nbc", a, a) - np.einsum("nbci,ni->nbc", curvature[active], d)
        det = j[:, 0, 0] * j[:, 1, 1] - j[:, 0, 1] * j[:, 1, 0]
        rhs = np.einsum("nbi,ni->nb", a, d)
        with np.errstate(divide="ignore", invalid="ignore"):
            step = np.stack([j[:, 1, 1] * rhs[:, 0] - j[:, 0, 1] * rhs[:, 1], j[:, 0, 0] * rhs[:, 1] - j[:, 1, 0] * rhs[:, 0]], axis=1) / det[:, None]
        size = np.abs(step).max(axis=1)
        good = np.isfinite(size) & (size < 1.0)
        at[active[good]] += step[good]
        found[active] = good & (size < 1e-8)
        active = active[good & (size > 1e-13)]
        if not active.size:
            break
    found &= (np.abs(at - start).max(axis=1) < 0.5)
    at[~found] = start[~found]
    return at, found


def _unit_normals(slopes: np.ndarray, x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Unit normals and stretches of facets ``x`` (n, 6, 3) from the slopes (n, 6, 2) of their functions."""
    c = np.cross(np.einsum("na,nai->ni", slopes[:, :, 0], x), np.einsum("na,nai->ni", slopes[:, :, 1], x))
    size = np.linalg.norm(c, axis=1)
    return c / size[:, None], size


def _make_points(mesh: Mesh, following: Any, other: Any, reach: float) -> _Points | None:
    """Cut the following side to the other one and put points on the pieces; None when nothing lies within the reach."""
    flat = _straightened(mesh)
    geo = ties._interface(flat, ties._side(flat, following.faces), ties._side(flat, other.faces), reach)
    pair, at, at_other, weight = [], [], [], []
    for fans, on_following, on_other, measure in ties._pieces(flat, geo, RULE_DEGREE):
        pair.append(np.repeat(fans, measure.shape[1]))
        at.append(on_following.reshape(-1, 2))
        at_other.append(on_other.reshape(-1, 2))
        weight.append(measure.ravel())
    if not pair or not sum(p.size for p in pair):
        return None
    pair, at, at_other, weight = np.concatenate(pair), np.concatenate(at), np.concatenate(at_other), np.concatenate(weight)
    # A sliver between two edges that all but coincide can have an area of round-off, of either sign. A point on it holds nothing, but
    # it would count as closed, and a body that touches there alone would pass for held.
    whole = weight > ties.ROUND_OFF_FACTOR * np.finfo(np.float64).eps * geo.area_dep[geo.pair_dep[pair]]
    if not whole.any():
        return None
    pair, at, at_other, weight = pair[whole], at[whole], at_other[whole], weight[whole]
    own, facing = geo.pair_dep[pair], geo.pair_ind[pair]
    order = np.lexsort((facing, own))  # stable: points of one pair of facets stay in the order of their pieces
    own, facing, at, at_other, weight = own[order], facing[order], at[order], at_other[order], weight[order]
    facet, partner = geo.dep.tris[own], geo.ind.tris[facing]
    x, y = mesh.nodes[mesh.tris[facet]], mesh.nodes[mesh.tris[partner]]
    place = np.einsum("na,nai->ni", tri6_shape(at), x)
    _, stretch = _unit_normals(tri6_grad(at), x)
    weight = weight * stretch / (2.0 * geo.area_dep[own])  # from the straight facet to the true one
    at_other, found = _closest(y, place, at_other)
    normal, _ = _unit_normals(tri6_grad(at_other), y)
    gap = np.einsum("ni,ni->n", normal, place - np.einsum("na,nai->ni", tri6_shape(at_other), y))
    edge = float(np.quantile(np.sqrt(4.0 * geo.area_dep[np.unique(own)] / math.sqrt(3.0)), EDGE_QUANTILE))
    return _Points(weight, facet, partner, at, at_other, normal, gap, edge, int((~found).sum()))


# ----------------------------------------------------------------------------------------------- the plan
@dataclass(frozen=True, eq=False)
class ContactPlan:
    """What becomes of one contact of a study, or the ``problem`` that stops it (``problem.error()`` is the exception).

    ``index`` is the position in ``study.contacts``; -1 stands for a problem of the study as a whole. A plan made without a
    mesh was judged by its kind and the options alone and has no points."""

    index: int
    kind: str = ""
    problem: ContactProblem | None = None
    notes: tuple[str, ...] = ()
    following: str = ""  # "a" or "b"
    reason: str = ""  # why that side
    faces_a: tuple[int, ...] = ()
    faces_b: tuple[int, ...] = ()
    finite: bool = False  # large deformation: the normal turns
    stiffness: float = 0.0  # Pa/m
    stiffness_given: bool = False
    soft_modulus: float = 0.0  # Pa, the smaller Young's modulus of the bodies that meet
    reach: float = 0.0  # m
    slip_limit: float = SLIP_LIMIT
    start_overlap: float = 0.0  # m, the largest overlap as meshed
    friction: float = 0.0  # the coefficient the contact is solved with; 0: no friction, whatever its kind
    stick_stiffness: float = 0.0  # Pa/m, with friction
    stick_given: bool = False  # an option set the stick stiffness
    points: _Points | None = field(default=None, repr=False)

    @property
    def ok(self) -> bool:
        return self.problem is None

    @property
    def edge(self) -> float:
        """Edge length of the contact mesh (m)."""
        return 0.0 if self.points is None else self.points.edge

    @property
    def n_points(self) -> int:
        return 0 if self.points is None else int(self.points.weight.size)


def _refuse(code: str, message: str, hint: str, **details: Any) -> NotSupportedError:
    return NotSupportedError(message, code=code, hint=hint, details=details)


def _wrong(code: str, message: str, hint: str, **details: Any) -> InputError:
    return InputError(message, code=code, hint=hint, details=details)


def arc_length_refusal() -> NotSupportedError:
    """The refusal of a contact under arc-length control."""
    return _refuse(ARC_LENGTH, "a sliding contact cannot be followed by arc length: the path has a kink wherever a point opens or closes",
                   "use load control (arc_length off), or drive the part by a prescribed displacement")


def _study_problem(study: StudySpec) -> FeaError | None:
    """What of the study as a whole this module cannot take."""
    if study.general_contact is not None:
        return _refuse(GENERAL, "general contact is not built in the in-house nonlinear solver",
                       "name the pairs of faces that can touch as frictionless contacts")
    if study.rigid_walls:
        return _refuse(RIGID_WALL, "a rigid wall is not built in the in-house nonlinear solver",
                       "model the wall as a stiff body with a fixed back and give the pair of faces a frictionless contact")
    return None


def _named_faces(contact: Any) -> set[int]:
    return {int(i) for side in (contact.faces_a, contact.faces_b) if getattr(side, "by", None) == "id" for i in side.ids}


def _judge_kind(study: StudySpec, index: int, contact: Any, friction: bool) -> None:
    """Raise what the kind of the contact, the type of the study and the names of the faces already rule out."""
    label = f"contact {index}"
    if contact.kind == "frictional":
        if not friction:
            raise _refuse(FRICTION, f"{label} is frictional: this run in the in-house nonlinear solver takes contact without friction only",
                          "run the study on CalculiX (backend: ccx), or make the contact frictionless if friction does not matter", contact=index)
        if not (math.isfinite(contact.friction) and contact.friction >= 0.0):
            raise _wrong(FRICTION, f"{label}: the friction coefficient must be a finite number of 0 or more, got {contact.friction!r}",
                         "give a coefficient of 0 or more (dry metals: 0.1 to 0.8)", contact=index)
    if StudyType(study.type) not in CONTACT_TYPES:
        raise _refuse(LINEAR_STUDY, f"{label} can open and slide, and a {StudyType(study.type).value} study here has no place for that",
                      "use a nonlinear_static study; or make the contact bonded if the bodies are joined there", contact=index)
    if bool(study.nonlinear.arc_length) or bool(study.solver.extra.get("nl_arc_length", False)):
        raise arc_length_refusal()
    a = _named_faces(contact.model_copy(update={"faces_b": contact.faces_a}))
    b = _named_faces(contact.model_copy(update={"faces_a": contact.faces_b}))
    if a & b:
        raise _wrong(SAME_FACE, f"{label}: face(s) {sorted(a & b)} are on both sides", "name every face on one side only", contact=index,
                     faces=sorted(a & b))
    for k, second in enumerate(study.contacts):
        twice = sorted((a | b) & _named_faces(second)) if k != index else []
        if twice:
            raise _wrong(SAME_FACE, f"{label} and {second.kind} contact {k} both have face(s) {twice}: the gap there would count twice",
                         "give each face to one contact; name all faces it can touch on the other side of that contact",
                         contact=index, contacts=sorted((index, k)), faces=twice)


def _plan_one(mesh: Mesh, study: StudySpec, index: int, contact: Any, materials: Mapping[int, Material], finite: bool,
              options: ContactOptions, notes: list[str]) -> ContactPlan:
    label = f"contact {index}"
    faces_a = ties._resolved_faces(contact.faces_a, f"{label}: faces_a")
    faces_b = ties._resolved_faces(contact.faces_b, f"{label}: faces_b")
    sides = {"a": ties._side(mesh, faces_a), "b": ties._side(mesh, faces_b)}
    same = sorted(set(sides["a"].bodies) & set(sides["b"].bodies))
    if same:
        raise _refuse(SELF, f"{label}: both sides belong to body(ies) {same}, and a body that touches itself is not built here",
                      "run the study on CalculiX if it takes the pair, or split the body where it touches itself", contact=index, bodies=same)
    shared = np.intersect1d(sides["a"].nodes, sides["b"].nodes, assume_unique=True)
    if shared.size:
        raise _wrong(SHARED_NODES, f"{label}: the two sides share {shared.size} node(s), so they cannot part there",
                     "mesh the bodies with nodes of their own at the contact (mesh.conformal_interfaces: false)", contact=index,
                     shared_nodes=int(shared.size))
    if options.following == "auto":
        following, reason = ties.choose_dependent(sides["a"], sides["b"], np.zeros(0, dtype=np.int64), tie=False)
    else:
        following, reason = options.following, "set by the option 'following'"
    mine, other = sides[following], sides["b" if following == "a" else "a"]
    reach = options.reach if options.reach is not None else mine.edge
    points = _make_points(mesh, mine, other, reach)
    if points is None:
        raise _wrong(NO_FACING_AREA, f"{label}: no part of side {following} faces the other side within the reach of {reach:.3g} m",
                     "check the faces of the contact; or raise nl_contact_reach (the largest starting gap that is paired) if they start farther apart",
                     contact=index, reach=reach)
    bodies = sorted(set(mine.bodies) | set(other.bodies))
    missing = [b for b in bodies if b not in materials]
    if missing:
        raise InputError(f"{label}: no material for body id(s) {missing}", hint="materials is a dict keyed by body id")
    soft = min(float(materials[b].youngs_modulus) for b in bodies)
    stiffness = options.stiffness if options.stiffness is not None else options.stiffness_factor * soft / points.edge
    coefficient = float(contact.friction) if contact.kind == "frictional" else 0.0
    stick = 0.0 if coefficient == 0.0 else options.stick_stiffness if options.stick_stiffness is not None else options.stick_ratio * stiffness
    overlap = max(0.0, -float(points.gap.min()))
    if overlap > 1e-6 * points.edge:
        notes.append(f"{label}: the sides overlap by up to {overlap:.3g} m as meshed; this presses in full from the first increment on")
    if points.not_found:
        notes.append(f"{label}: {points.not_found} of {points.weight.size} points have no clear closest place on the curved facets of the other "
                     "side and are measured where the straight facets lie on each other")
    return ContactPlan(
        index, contact.kind, notes=tuple(notes), following=following, reason=reason, faces_a=faces_a, faces_b=faces_b, finite=finite,
        stiffness=float(stiffness), stiffness_given=options.stiffness is not None, soft_modulus=soft, reach=float(reach),
        slip_limit=SLIP_LIMIT if options.slip_limit is None else options.slip_limit, start_overlap=overlap, points=points,
        friction=coefficient, stick_stiffness=float(stick), stick_given=coefficient > 0.0 and options.stick_given)


def _idle_stick_option(study: StudySpec, options: ContactOptions | Mapping[str, Any] | None) -> FeaError | None:
    """The refusal of a stick option that no contact of the study would use. Options that are wrong by themselves are judged elsewhere."""
    try:
        chosen = ContactOptions.of(options)
    except FeaError:
        return None
    if not chosen.stick_given or any(contact.kind == "frictional" and contact.friction != 0.0 for contact in study.contacts):
        return None
    return _bad_option("a stick stiffness is given (contact option 'stick_stiffness' or 'stick_ratio') and no contact has friction to use it",
                       "leave nl_contact_stick_stiffness and nl_contact_stick_ratio out, or give a frictional contact a coefficient above 0")


def plan_contacts(mesh: Mesh | None, study: StudySpec, materials: Mapping[int, Material] | None, *, finite: bool,
                  options: ContactOptions | Mapping[str, Any] | None = None, friction: bool = False) -> list[ContactPlan]:
    """Judge every contact of a study that is not bonded: one ``ContactPlan`` each, in the order of ``study.contacts``.

    It raises nothing: a plan that cannot be built carries its ``problem``, and ``ContactSet`` raises the first of them.
    ``finite`` says that the material model is one of large deformation. ``options`` is a ``ContactOptions`` or a mapping of its
    field names. Without a mesh (or with faces that are not resolved to ids) the kinds and the options are judged alone.
    General contact, rigid walls and a stick option that no contact would use are problems of the whole study: a plan of its own with the
    index -1, first in the list. ``friction`` says that the caller takes contacts with friction and keeps their state; without it a
    frictional contact is refused (``contact_friction``).
    """
    out = []
    problem = _study_problem(study)
    if problem is not None:
        out.append(ContactPlan(-1, problem=ContactProblem.of(problem)))
    problem = _idle_stick_option(study, options)
    if problem is not None:
        out.append(ContactPlan(-1, problem=ContactProblem.of(problem)))
    materials = {} if materials is None else {int(k): m for k, m in materials.items()}
    for index, contact in enumerate(study.contacts):
        if contact.kind == "bonded":
            continue
        notes: list[str] = []
        try:
            _judge_kind(study, index, contact, friction)
            chosen = ContactOptions.of(options)
            if contact.kind == "frictional":
                if contact.friction == 0.0:
                    notes.append(f"contact {index} is frictional with the coefficient 0 and is solved as a contact without friction")
            elif contact.friction:
                notes.append(f"contact {index} is frictionless: its friction value {contact.friction:g} is not used")
            if chosen.slip_limit is not None and chosen.slip_limit > SLIP_LIMIT:
                notes.append(f"contact {index}: the slip limit was raised from {SLIP_LIMIT:g} to {chosen.slip_limit:g} of an edge; stresses beside a "
                             "contact that slides so far can be wrong by tens of percent of the pressure")
            resolved = all(getattr(side, "by", None) == "id" for side in (contact.faces_a, contact.faces_b))
            if mesh is None or not resolved:
                out.append(ContactPlan(index, contact.kind, notes=tuple(notes), finite=finite))
            else:
                out.append(_plan_one(mesh, study, index, contact, materials, finite, chosen, notes))
        except FeaError as error:
            out.append(ContactPlan(index, contact.kind, problem=ContactProblem.of(error), notes=tuple(notes), finite=finite))
    return out


# ------------------------------------------------------------------------------------------- the evaluation
@dataclass(eq=False)
class _NodePattern:
    """The pairs of nodes that any two facets with a common point couple, as block CSR."""

    indptr: np.ndarray
    indices: np.ndarray
    slots: np.ndarray  # (n_pairs, 144) place of every pair of nodes of a pair of facets
    n_nodes: int

    @property
    def row(self) -> np.ndarray:
        return np.repeat(np.arange(self.n_nodes, dtype=np.int64), np.diff(self.indptr))


@dataclass(eq=False)
class ContactEvaluation:
    """The contact at one displacement. Forces and matrix are in the axes of the displacement given (global from
    ``ContactSet.evaluate``, those of the driver from ``ContactLink.to_driver``)."""

    force: np.ndarray  # (n_dof,) N, an internal force: it is added to f_int
    closed: np.ndarray  # (n_points,) bool
    #: Force that the points which help to close a gap would add to ``force`` if they were closed; None when none helps. The
    #: linear solve takes it off its right-hand side. It is no part of the residual.
    closing_force: np.ndarray | None = None
    blocks: np.ndarray | None = None  # (n_blocks, 3, 3) the stiffness on the pattern of the nodes
    pattern: _NodePattern | None = field(default=None, repr=False)
    sliding: np.ndarray | None = None  # (n_points,) bool: the points at the friction limit; None for a set without friction

    @property
    def helped(self) -> bool:
        """Whether points that are open take part in the matrix (the first touch)."""
        return self.closing_force is not None

    @property
    def n_closed(self) -> int:
        return int(np.count_nonzero(self.closed))

    @property
    def matrix(self) -> sp.csr_array | None:
        """The stiffness as CSR (n_dof, n_dof). Its pattern is the same whichever points are closed: zeros are stored."""
        if self.blocks is None:
            return None
        n = 3 * self.pattern.n_nodes
        return sp.csr_array(sp.bsr_array((self.blocks, self.pattern.indices, self.pattern.indptr), shape=(n, n)).tocsr())

    def times(self, v: np.ndarray) -> np.ndarray:
        """The stiffness times a displacement (n_dof,)."""
        n = 3 * self.pattern.n_nodes
        return sp.bsr_array((self.blocks, self.pattern.indices, self.pattern.indptr), shape=(n, n)) @ v


@dataclass(frozen=True, eq=False)
class FrictionState:
    """What the contacts with friction remember at the start of an increment. The driver keeps it; ``ContactSet.advance`` makes the next one.

    Only ``elastic`` is new information: the other two follow from the displacement. Rows of contacts without friction are zero."""

    elastic: np.ndarray  # (n_points, 2) m, the part of the slide that the stick stiffness carries; the shear is Kt times it
    slip: np.ndarray  # (n_points, 2) m, the slide since the start of the run
    gap: np.ndarray  # (n_points,) m
    sliding: np.ndarray  # (n_points,) bool, for the report: the points at the limit when the increment ended


@dataclass(frozen=True)
class StopJudgement:
    """Why a run with friction found no equilibrium (``ContactSet.judge_stop``)."""

    slides: bool  # a body slides away: the loads need more friction than there is
    tips: bool  # no pressures and no friction at the points balance the loads, whatever the coefficient
    motions: tuple[str, ...] = ()  # the motion that the loads drive and nothing holds, in plain words
    sliding_share: float | None = None  # at the iterate given
    rest: float = 0.0  # share of the loads on the free motions that no pressures with the friction of the study balance
    rest_any_friction: float = 0.0  # and with a coefficient so large that friction holds what pressure can hold
    proven: bool = False  # the body slides whatever the pressures are: this does not rest on the iterate
    in_the_way: tuple[int, ...] = ()  # open contacts that ``motions`` closes: they catch the body, so the share does not name the stop


@dataclass(frozen=True)
class BesideOpen:
    """The share of the friction limit with the points left out that do not stop the body (``ContactSet.share_beside_open``)."""

    share: float
    motion: np.ndarray  # at which it is reached, on the loose motions
    open_contacts: tuple[int, ...]  # the contacts whose open points could hold one of the motions looked at
    in_the_way: tuple[int, ...]  # those of them that ``motion`` closes: they catch the body
    left: tuple[int, ...] = ()  # the contacts that press, and that ``motion`` moves away from
    bound: float | None = None  # no motion of the kind looked at has a larger share


@dataclass(frozen=True)
class FreeMotions:
    """Rigid motions of the bodies in plain words: what supports and ties leave free, and what is left with every point closed."""

    without_contact: tuple[str, ...] = ()
    with_contact: tuple[str, ...] = ()
    by_friction: tuple[str, ...] = ()  # those that supports, ties and the pressure of all points leave free: friction alone holds them
    friction: bool = False  # a contact of the set has friction

    @property
    def held_by_contact(self) -> bool:
        """Contact alone holds a motion: the run can lose the body (``contact_lost``)."""
        return bool(self.without_contact) and not self.with_contact

    @property
    def problem(self) -> ContactProblem | None:
        """``contact_free_motion`` when a motion is free even with contact closed."""
        if not self.with_contact:
            return None
        return ContactProblem.of(_wrong(
            FREE_MOTION, f"the model is not held: {len(self.with_contact)} rigid motion(s) are free even with every contact closed "
            f"({'; '.join(self.with_contact)})",
            "add supports against the motions named: "
            + ("a contact holds a body across its faces, and along them only where it has friction" if self.friction else
               "a contact without friction holds a body across its faces and not along them"),
            free_motions=list(self.with_contact), rigid_body_modes=len(self.with_contact)))

    @property
    def note(self) -> str:
        """What the result should say, "" when supports and ties hold every motion."""
        if not self.held_by_contact:
            return ""
        text = "held by contact alone (the supports do not hold these motions): " + "; ".join(self.without_contact)
        return text + (f"; held by friction alone: {'; '.join(self.by_friction)}" if self.by_friction else "")


class _Pieces:
    """The rigid motions of the pieces of a mesh: six numbers each, a translation and a rotation about the centre of the piece in
    units of its size, so that a unit rotation moves its far points by about one."""

    def __init__(self, mesh: Mesh):
        self.mesh = mesh
        self.piece = _rigid_pieces(mesh, _NO_CONTACTS)
        self.n = n = int(self.piece.max()) + 1
        tets = mesh.tets.astype(np.int64)
        key = np.unique(tets.ravel() * n + np.repeat(self.piece, tets.shape[1]))  # sorted by node, then piece
        node, piece = key // n, key % n
        x = mesh.nodes[node]
        centre = np.column_stack([np.bincount(piece, weights=x[:, k], minlength=n) for k in range(3)]) / np.bincount(piece, minlength=n)[:, None]
        low, high = np.full((n, 3), np.inf), np.full((n, 3), -np.inf)
        np.minimum.at(low, piece, x)
        np.maximum.at(high, piece, x)
        size = np.maximum(0.5 * np.linalg.norm(high - low, axis=1), np.finfo(float).tiny)
        arm = (x - centre[piece]) / size[piece, None]
        moves = np.concatenate([np.broadcast_to(np.eye(3), (len(arm), 3, 3)), np.cross(arm[:, None, :], np.eye(3)[None])], axis=2)
        first = np.r_[True, node[1:] != node[:-1]]
        own = np.flatnonzero(first)
        #: (n_dof, 6 n) the motion of every node with the first piece it belongs to
        self.motions = self._rows(moves, piece, own, 3 * node[own], mesh.n_dof)
        link = np.flatnonzero(~first)  # pieces that touch at a node must move it alike
        start = 3 * np.arange(link.size, dtype=np.int64)
        self.shared = self._rows(moves, piece, own[np.cumsum(first) - 1][link], start, 3 * link.size) - self._rows(moves, piece, link, start, 3 * link.size)

    def _rows(self, moves: np.ndarray, piece: np.ndarray, which: np.ndarray, start: np.ndarray, n_rows: int) -> sp.csr_array:
        rows = start[:, None, None] + np.arange(3)[None, :, None] + np.zeros((1, 1, 6), dtype=np.int64)
        cols = 6 * piece[which][:, None, None] + np.arange(6)[None, None, :] + np.zeros((1, 3, 1), dtype=np.int64)
        return sp.csr_array((moves[which].ravel(), (rows.ravel(), cols.ravel())), shape=(n_rows, 6 * self.n))

    def left_free(self, fixed: np.ndarray, frame: NodalFrame | None, reduction: Reduction) -> np.ndarray:
        """Orthonormal rows (m, 6 n) that span the motions which supports and ties do not resist."""
        local = self.motions if frame is None else sp.csr_array(_turn(frame).T @ self.motions)
        held = sp.csr_array(sp.vstack([local[fixed], self.shared], format="csr"))
        null = _null_space(_row_space(held), 6 * self.n)
        if reduction.tied and len(null):
            rows = sp.csr_array(local[reduction.dependent_dofs] - reduction.weights @ local[reduction.kept_dofs])
            _, s, vh = np.linalg.svd(_row_space(rows) @ null.T, full_matrices=True)
            null = vh[int((s > RELATION_MOTION_TOL * math.sqrt(max(rows.shape[0], 1))).sum()):] @ null
        return null

    def describe(self, null: np.ndarray) -> tuple[str, ...]:
        """The motions of each piece in turn, with the pieces before it held still."""
        out = []
        for i in range(self.n):
            if not len(null):
                break
            u, s, vh = np.linalg.svd(null[:, 6 * i : 6 * i + 6], full_matrices=True)
            share = int((s > 1e-6).sum())
            if share:
                bodies = np.unique(self.mesh.tet_body[self.piece == i]).tolist()
                where = f"bodies {bodies}" if len(bodies) > 1 else f"body {bodies[0]}"
                out += [f"{where}: {text}" for text in _describe_motions(vh[:share])]
            null = (u.T @ null)[share:]
        return tuple(out)

    def describe_one(self, motion: np.ndarray) -> tuple[str, ...]:
        """One motion (6 per piece) in words: for each piece that takes part the movement of its middle and its turn, without what is small."""
        parts, out = np.asarray(motion).reshape(self.n, 2, 3), []
        least = 0.1 * np.linalg.norm(parts, axis=2).max(initial=0.0)
        for i in range(self.n):
            bodies = np.unique(self.mesh.tet_body[self.piece == i]).tolist()
            where = f"bodies {bodies}" if len(bodies) > 1 else f"body {bodies[0]}"
            for words, part in zip(("translation along", "rotation about"), parts[i], strict=True):
                size = float(np.linalg.norm(part))
                if size == 0.0 or size < least:
                    continue
                way = np.where(np.abs(part) < 0.02 * size, 0.0, part) / size
                axis = "xyz"[int(np.abs(way).argmax())] if np.count_nonzero(way) == 1 else f"({way[0]:.3f}, {way[1]:.3f}, {way[2]:.3f})"
                out.append(f"{where}: {words} {axis}")
        return tuple(out)


def _turn(frame: NodalFrame) -> sp.csr_array:
    """The rotation of the driver's nodal axes as a matrix: ``u = Q u_local``."""
    q = np.tile(np.eye(3), (frame.n_nodes, 1, 1))
    q[frame.nodes] = frame.q
    n = np.arange(frame.n_nodes + 1)
    return sp.csr_array(sp.bsr_array((q, n[:-1], n), shape=(3 * frame.n_nodes, 3 * frame.n_nodes)).tocsr())


#: The permutation symbol, for the derivatives of cross products.
_EPS = np.zeros((3, 3, 3))
_EPS[0, 1, 2] = _EPS[1, 2, 0] = _EPS[2, 0, 1] = 1.0
_EPS[0, 2, 1] = _EPS[2, 1, 0] = _EPS[1, 0, 2] = -1.0


@dataclass(eq=False)
class _Shape:
    """The points on the deformed bodies."""

    d: np.ndarray  # (n, 3) from the place on the other side to the point
    normal: np.ndarray  # (n, 3)
    gap: np.ndarray  # (n,)


class _Jet:
    """A function of nine numbers (the vector ``d`` and the two slopes of a facet) with its first and, if wanted, second derivatives."""

    def __init__(self, value: np.ndarray, first: np.ndarray, second: np.ndarray | None):
        self.value, self.first, self.second = value, first, second  # (n,), (n, 9), (n, 9, 9)

    @classmethod
    def dot(cls, vectors: np.ndarray, i: int, j: int, second: bool) -> _Jet:
        """The scalar product of two of the three vectors (n, 3, 3)."""
        n = len(vectors)
        first = np.zeros((n, 3, 3))
        first[:, i] += vectors[:, j]
        first[:, j] += vectors[:, i]
        twice = None
        if second:
            twice = np.zeros((n, 3, 3, 3, 3))
            twice[:, i, :, j, :] += np.eye(3)
            twice[:, j, :, i, :] += np.eye(3)
            twice = twice.reshape(n, 9, 9)
        return cls(np.einsum("nk,nk->n", vectors[:, i], vectors[:, j]), first.reshape(n, 9), twice)

    def __mul__(self, other: _Jet) -> _Jet:
        second = None
        if self.second is not None:
            cross = np.einsum("na,nb->nab", self.first, other.first)
            second = self.value[:, None, None] * other.second + other.value[:, None, None] * self.second + cross + cross.transpose(0, 2, 1)
        return _Jet(self.value * other.value, self.value[:, None] * other.first + other.value[:, None] * self.first, second)

    def __sub__(self, other: _Jet) -> _Jet:
        return _Jet(self.value - other.value, self.first - other.first, None if self.second is None else self.second - other.second)

    def over_root(self) -> _Jet:
        """One over the square root."""
        value = self.value**-0.5
        slope, bend = -0.5 * value / self.value, 0.75 * value / self.value**2
        second = None
        if self.second is not None:
            second = slope[:, None, None] * self.second + bend[:, None, None] * np.einsum("na,nb->nab", self.first, self.first)
        return _Jet(value, slope[:, None] * self.first, second)


@dataclass(eq=False)
class _Law:
    """The friction law at the points that have a coefficient (``ContactSet._rough``), in their order."""

    closed: np.ndarray  # (m,) bool
    sliding: np.ndarray  # (m,) bool
    shear: np.ndarray  # (m, 2) Pa, along the two unit vectors: positive resists a positive slide of the following side
    way: np.ndarray  # (m, 2) unit vector of the shear where the point slides, else zero
    size: np.ndarray  # (m,) m, of the trial elastic slip
    limit: np.ndarray  # (m,) Pa
    share: np.ndarray  # (m,) share of the movement of the increment that counts
    share_slope: np.ndarray  # (m,) its derivative by the gap
    move: np.ndarray  # (m, 2) m, the slide in this increment


@dataclass(eq=False)
class _FrictionWork:
    """What decides whether a body slides, on the loose motions (``ContactSet._friction_work``)."""

    loads: np.ndarray  # (m,) the work of what friction carries, less what is out of balance
    moves: np.ndarray  # (n_rough, 2, m) the slide of the points with a coefficient
    holds: np.ndarray  # (n_rough,) N, the friction each of them can carry
    push: np.ndarray  # (n_points,) N, the pressing force of every point


@dataclass(eq=False)
class _Share:
    low: float  # the share reached
    motion: np.ndarray  # there, on the loose motions
    high: float  # what no motion exceeds; ``low`` where that is not known


def largest_share(loads: np.ndarray, moves: np.ndarray, holds: np.ndarray) -> tuple[float, np.ndarray]:
    """The largest value over all motions ``v`` of (work of the loads) / (work that friction can take up), and that motion.

    ``loads`` (q,) is the work on each of ``q`` unit motions, ``moves`` (n, 2, q) the movement of the points along the face for them, and
    ``holds`` (n,) the friction force each point can carry (N). The ratio is ``loads . v / sum holds |moves v|``: at 1 the loads are
    the most that friction with those forces can balance. Infinite where the loads drive a motion that no point with a
    force resists. The ratio does not depend on the length of ``v``, which is one here: loads far below the limit give a share far below 1."""
    low, motion, high = share_bounds(loads, moves, holds)
    if math.isfinite(high) and high - low > SHARE_UNSURE * high:
        log.warning("the share of the friction limit is known only to lie between %.5g and %.5g", low, high)
    return low, motion


def share_bounds(loads: np.ndarray, moves: np.ndarray, holds: np.ndarray) -> tuple[float, np.ndarray, float]:
    """``largest_share`` with a bound from above: the share reached, its motion, and the number that no motion can exceed.

    The smallest ``sum holds |moves v|`` with ``loads . v = 1``. At the best motion some joints often do not move at all, where the sum has a
    kink: ``|w|`` is replaced by ``sqrt(|w|^2 + soft^2)``, solved with Newton steps, and ``soft`` goes down to nothing. The bound: the forces
    ``holds way`` of a step balance ``pull`` times the loads but for a rest, and the smallest forces that carry the rest are added. Forces that balance the
    loads and stay below ``t holds`` prove a share of at most ``t``. The motions are first turned and scaled so that friction resists each
    alike: a light body on a heavy one counts for as much as the heavy one.

    Two limits. A motion that friction resists with less than 1e-20 of the most (1e-10 in its square root) counts as not resisted. Loads on such motions
    of up to 1e-6 of all loads are taken for the rounding of an iterate and left out of the share; above 1e-12 the bound is infinite then."""
    size, count = float(np.linalg.norm(loads)), loads.size
    if size == 0.0:
        return 0.0, np.zeros(count), 0.0
    presses = holds > 0.0
    if not presses.any():
        return math.inf, loads / size, math.inf
    top = float(holds[presses].max())
    moves, holds = moves[presses], holds[presses] / top
    # the square root of the resistance and not the resistance itself: that keeps a body whose friction is 1e-12 of another's
    _, s, turn = np.linalg.svd(np.linalg.qr((np.sqrt(holds)[:, None, None] * moves).reshape(-1, count), mode="r"), full_matrices=True)
    s = np.r_[s, np.zeros(count - s.size)]
    held = s > 1e-10 * s[0]
    want = turn @ (loads / size)
    unheld = float(np.linalg.norm(want[~held]))
    if unheld > 1e-6:
        free = want[~held] @ turn[~held]
        return math.inf, free / np.linalg.norm(free), math.inf
    basis = turn[held].T / s[held]
    rows, want = moves @ basis, loads / size @ basis
    length = float(want @ want)
    x = best = want / length
    across = np.linalg.svd(want[None], full_matrices=True)[2][1:]  # the changes of x that keep the work of the loads
    soft = first = float(np.linalg.norm(rows @ x, axis=1).max())
    low, high, blind = 0.0, math.inf, 0
    for _ in range(SHARE_STEPS):
        slide = rows @ x
        root = np.sqrt(np.einsum("ni,ni->n", slide, slide) + soft * soft)
        way = slide / root[:, None]
        ratio = 1.0 / float(holds @ np.linalg.norm(slide, axis=1))
        if ratio > low:
            low, best = ratio, x
        if not len(across):  # one motion: nothing to choose
            high = low
            break
        force = np.einsum("n,ni,nia->a", holds, way, rows, optimize=True)
        pull = float(force @ want) / length
        rest = np.linalg.norm(rows @ (force - pull * want), axis=1)
        if pull > 0.0:
            high = min(high, float((np.linalg.norm(way, axis=1) + rest).max()) / pull)
        if high - low <= SHARE_GAP * high or soft < 1e-13 * first:
            break
        slope, along, weight = across @ force, np.einsum("ni,nia->na", way, rows), holds / root
        now, whole = float(holds @ root), np.einsum("n,nia,nib->ab", weight, rows, rows, optimize=True)
        turned = np.einsum("n,na,nb->ab", weight, along, along, optimize=True)
        # Newton's step (1). Where the sum is nearly straight along it, that is far too long: then the best of steps on the way to the one of
        # reweighted least squares (0), which never fails but is slow
        found, exact = (math.inf, x), False
        for newton in (1.0, 0.999, 0.97, 0.7, 0.0):
            bend = across @ (whole - newton * turned) @ across.T
            scale = 1.0 / np.sqrt(np.maximum(np.diag(bend), np.finfo(float).tiny))
            step = -scale * np.linalg.lstsq(bend * scale * scale[:, None], scale * slope, rcond=1e-14)[0]
            gain = -float(slope @ step)
            if newton == 1.0 and gain <= 1e-13 * now:  # below the rounding of the sum, which cannot judge the step: a few are taken as they are
                found, exact = (now, x + step @ across), True
                break
            for part in (1.0, 0.5, 0.25, 0.1):
                there = x + part * (step @ across)
                tried = rows @ there
                value = float(holds @ np.sqrt(np.einsum("ni,ni->n", tried, tried) + soft * soft))
                if value < found[0]:
                    found = value, there
                if value <= now - 1e-4 * part * gain:
                    break
            if newton == 1.0 and part == 1.0:
                break
        x = found[1] if found[0] <= now else x
        blind = blind + 1 if exact else 0
        if rest.max() <= 10.0 * soft / first or blind > 5:
            soft, blind = 0.1 * soft, 0
    motion = basis @ best
    return low * size / top, motion / np.linalg.norm(motion), max(low, high) * size / top if unheld <= 1e-12 else math.inf


def balance_rest(loads: np.ndarray, across: np.ndarray, along: np.ndarray, friction: np.ndarray) -> tuple[float, np.ndarray]:
    """The share of ``loads`` that no pressures at the points balance, whatever their size, and the motion that is left without a hold.

    ``loads`` (m,) is the work on ``m`` motions of the bodies, ``across`` (n, m) and ``along`` (n, 2, m) how the gap and the slide of the points
    change with them, ``friction`` (n,) the coefficients. The unknowns are a force of 0 or more at every point and friction within its
    cone. Non-negative least squares over the cones: the best column of every point for the present rest is known in closed form, so
    columns are taken one at a time."""
    size = float(np.linalg.norm(loads))
    if size == 0.0:
        return 0.0, np.zeros(loads.size)
    want = loads / size
    rest, columns = want, np.zeros((loads.size, 0))
    for _ in range(BALANCE_STEPS):
        if np.linalg.norm(rest) < 0.1 * BALANCE_TOL:
            break
        pull = along @ rest
        length = np.linalg.norm(pull, axis=1)
        pull /= np.maximum(length, np.finfo(float).tiny)[:, None]
        offered = friction[:, None] * np.einsum("ni,nim->nm", pull, along) - across
        norm = np.linalg.norm(offered, axis=1)
        gain = (offered @ rest) / np.maximum(norm, np.finfo(float).tiny)
        at = int(gain.argmax())
        if gain[at] <= 1e-9 * np.linalg.norm(rest):
            break
        columns = np.column_stack([columns, offered[at] / norm[at]])
        force, _ = nnls(columns, want)
        columns = columns[:, force > 0.0]
        rest = want - columns @ force[force > 0.0]
    return float(np.linalg.norm(rest)), rest


class ContactSet:
    """All sliding contacts of a run: the points of every plan in one table, and what they do at a displacement.

    Displacements are (n_dof,) or (n_nodes, 3) in global axes. A plan with a problem raises it here. The set holds nothing of a run
    but which rigid motions the supports leave free (``link``): the state of the friction is the caller's. So one set serves one run at a time and any number after each other.
    """

    def __init__(self, mesh: Mesh, plans: Sequence[ContactPlan]):
        for plan in plans:
            if plan.problem is not None:
                raise plan.problem.error()
            if plan.points is None:
                raise InputError(f"the plan of contact {plan.index} was made without a mesh", code=OPTION,
                                 hint="call plan_contacts with the mesh and the resolved study")
        if not plans:
            raise InputError("a contact set needs at least one contact", code=OPTION, hint="leave contact out for a run without one")
        if len({plan.finite for plan in plans}) > 1:
            raise InputError("the contacts of a run must all be planned for the same kind of deformation", code=KINEMATICS,
                             hint="make all plans in one call of plan_contacts")
        self.mesh, self.plans, self.finite = mesh, tuple(plans), bool(plans[0].finite)

        def joined(name: str) -> np.ndarray:
            return np.concatenate([getattr(plan.points, name) for plan in self.plans])

        counts = [plan.n_points for plan in self.plans]
        self.n_points = int(sum(counts))
        self.owner = np.repeat(np.arange(len(self.plans)), counts)  # the position in ``plans`` of every point
        self._ranges = np.cumsum([0, *counts])
        self.stiffness = np.repeat([plan.stiffness for plan in self.plans], counts)
        self.weight, self.normal, self.start_gap = joined("weight"), joined("normal"), joined("gap")
        self._facet, self._other, self._at, self._at_other = joined("facet"), joined("other"), joined("at"), joined("at_other")
        self.nodes, self.other_nodes = mesh.tris[self._facet].astype(np.int64), mesh.tris[self._other].astype(np.int64)
        self.shape, self.other_shape = tri6_shape(self._at), tri6_shape(self._at_other)
        self._slopes, self._other_slopes = tri6_grad(self._at), tri6_grad(self._at_other)
        self._first_stretch = _unit_normals(self._slopes, mesh.nodes[self.nodes])[1]
        both = np.concatenate([self.nodes, self.other_nodes], axis=1)  # (n, 12)
        self._dofs = (3 * both[:, :, None] + np.arange(3)).reshape(self.n_points, 36)
        self._functions = np.concatenate([self.shape, -self.other_shape], axis=1)  # (n, 12)
        rows = np.repeat(np.arange(self.n_points), 36)
        #: (n_points, n_dof) dg/du at the start; with small deformation at any time.
        self.gap_rows = sp.csr_array(((self._functions[:, :, None] * self.normal[:, None, :]).ravel(), (rows, self._dofs.ravel())),
                                     shape=(self.n_points, mesh.n_dof))
        if self.finite:  # (n, 3, 12): d and the two slopes of the other facet from the places of the twelve nodes
            self._maps = np.zeros((self.n_points, 3, 12))
            self._maps[:, 0] = self._functions
            self._maps[:, 1:, 6:] = self._other_slopes.transpose(0, 2, 1)
        self._edge = np.minimum(_shortest_edges(mesh, self._facet), _shortest_edges(mesh, self._other))
        self._reach = np.repeat([plan.reach for plan in self.plans], counts)
        self._slip_limit = np.repeat([plan.slip_limit for plan in self.plans], counts)
        self._band = np.array([CLOSING_BAND * plan.edge for plan in self.plans])
        self._pattern: _NodePattern | None = None
        self._face_of: np.ndarray | None = None  # ``_faces``
        self._pieces: _Pieces | None = None
        #: The rows of the gaps on the motions that supports and ties leave free, set by ``link``; None: no help for the first touch.
        self._loose: np.ndarray | None = None
        self._null = np.zeros((0, 0))  # those motions, orthonormal rows
        self._loose_scale = 0.0
        self.friction = np.repeat([plan.friction for plan in self.plans], counts)  # the coefficient of every point
        self.stick_stiffness = np.repeat([plan.stick_stiffness for plan in self.plans], counts)
        #: Whether any contact has a coefficient above 0. Without one every line below runs as it did before there was friction.
        self.has_friction = bool((self.friction > 0.0).any())
        self._loose_along: np.ndarray | None = None  # (n_points, 2, m) the rows of the slides on the loose motions, with friction
        self._gliding = np.zeros((0, 0))  # combinations of the loose motions that the pressure of all points leaves free, rows
        if self.has_friction:
            self._rough = np.flatnonzero(self.friction > 0.0)
            first = np.einsum("na,nai->ni", self._other_slopes[:, :, 0], mesh.nodes[self.other_nodes])
            first /= np.linalg.norm(first, axis=1)[:, None]
            #: (n_points, 2, 3) the two unit vectors in the face of the other side: along its first slope, and across that.
            self._along = np.stack([first, np.cross(self.normal, first)], axis=1)
            self._start_slip = np.zeros((self.n_points, 2))
            if self.finite:
                self._start_slip = self._slips(np.zeros(mesh.n_dof))
        self.closing_evaluations = 0  # how often the help was on since the last ``link``
        self.seconds = 0.0

    # ------------------------------------------------------------------ kinematics
    def _places(self, u: np.ndarray) -> np.ndarray:
        u = np.asarray(u, dtype=np.float64)
        if u.size != self.mesh.n_dof:
            raise InputError(f"the displacement has {u.size} values, the mesh {self.mesh.n_dof} degrees of freedom")
        return self.mesh.nodes + u.reshape(-1, 3)

    def _deformed(self, u: np.ndarray) -> _Shape:
        x = self._places(u)
        xm = x[self.other_nodes]
        d = np.einsum("na,nai->ni", self.shape, x[self.nodes]) - np.einsum("na,nai->ni", self.other_shape, xm)
        if not self.finite:
            return _Shape(d, self.normal, self.start_gap + self.gap_rows @ np.asarray(u, dtype=np.float64).reshape(-1))
        normal, _ = _unit_normals(self._other_slopes, xm)
        return _Shape(d, normal, np.einsum("ni,ni->n", d, normal))

    def gap(self, u: np.ndarray) -> np.ndarray:
        """The gap of every point (m): positive open, negative overlap."""
        return self._deformed(u).gap

    def pressure(self, gap: np.ndarray) -> np.ndarray:
        """The pressure of the law, a force per undeformed area (Pa)."""
        return np.maximum(-self.stiffness * gap, 0.0)

    def _derivatives(self, u: np.ndarray, points: np.ndarray, d: np.ndarray, second: bool) -> tuple[np.ndarray, np.ndarray | None]:
        """First (n, 3, 3) and second (n, 3, 3, 3, 3) derivatives of the gap by ``d``, ``a1`` and ``a2`` at some points."""
        x = self._places(u)[self.other_nodes[points]]
        a = np.einsum("nab,nai->nbi", self._other_slopes[points], x)
        a1, a2 = a[:, 0], a[:, 1]
        c = np.cross(a1, a2)
        size = np.linalg.norm(c, axis=1)
        n, t = c / size[:, None], np.einsum("ni,ni->n", d, c)
        zero = np.zeros_like(d)
        t1 = np.stack([c, np.cross(a2, d), np.cross(d, a1)], axis=1)  # of t = d . c
        s1 = np.stack([zero, np.cross(a2, n), np.cross(n, a1)], axis=1)  # of |c|
        first = t1 / size[:, None, None] - (t / size**2)[:, None, None] * s1
        if not second:
            return first, None
        m = len(d)
        t2 = np.zeros((m, 3, 3, 3, 3))
        t2[:, 0, :, 1, :] = np.einsum("ijk,nk->nij", _EPS, a2)
        t2[:, 0, :, 2, :] = np.einsum("ijk,nj->nik", _EPS, a1)
        t2[:, 1, :, 2, :] = np.einsum("ijk,ni->njk", _EPS, d)
        t2 = t2 + t2.transpose(0, 3, 4, 1, 2)
        c1 = np.zeros((m, 3, 3, 3))  # dc_i / d(a1, a2)
        c1[:, :, 1, :] = t2[:, 0, :, 1, :]
        c1[:, :, 2, :] = t2[:, 0, :, 2, :]
        cc = np.zeros((m, 3, 3, 3, 3))
        cc[:, 1, :, 2, :] = np.einsum("ijk,ni->njk", _EPS, n)
        cc = cc + cc.transpose(0, 3, 4, 1, 2)

        def outer(p: np.ndarray, q: np.ndarray) -> np.ndarray:
            return np.einsum("naj,nbk->najbk", p, q)

        def by(v: np.ndarray) -> np.ndarray:
            return v[:, None, None, None, None]

        s2 = (np.einsum("niaj,nibk->najbk", c1, c1) - outer(s1, s1)) / by(size) + cc
        mixed = outer(t1, s1)
        out = t2 / by(size) - (mixed + mixed.transpose(0, 3, 4, 1, 2)) / by(size**2) - by(t / size**2) * s2 + by(2.0 * t / size**3) * outer(s1, s1)
        return first, out

    def _force(self, u: np.ndarray, shape: _Shape, share: np.ndarray) -> np.ndarray:
        """``- sum share dg/du`` (n_dof,) for a force ``share`` (N) at every point."""
        if not self.finite:
            return -(self.gap_rows.T @ share)
        on = np.flatnonzero(share)
        first, _ = self._derivatives(u, on, shape.d[on], False)
        nodal = np.einsum("n,naj,nab->nbj", -share[on], first, self._maps[on], optimize=True)
        return np.bincount(self._dofs[on].ravel(), weights=nodal.ravel(), minlength=self.mesh.n_dof)

    # ------------------------------------------------------------------ friction
    def _slopes_now(self, u: np.ndarray, points: np.ndarray | slice = slice(None)) -> np.ndarray:
        """The two slopes of the other facet at the points, (n, 2, 3), on the deformed bodies."""
        return np.einsum("nab,nai->nbi", self._other_slopes[points], self._places(u)[self.other_nodes[points]])

    def _slips(self, u: np.ndarray) -> np.ndarray:
        """The slide (n_points, 2) of every point along the two unit vectors since the start of the run (m)."""
        if not self.finite:  # from the displacement alone: the places would only add their round-off
            moved = np.asarray(u, dtype=np.float64).reshape(-1, 3)
            both = np.concatenate([self.nodes, self.other_nodes], axis=1)
            return np.einsum("nij,nj->ni", self._along, np.einsum("nc,ncj->nj", self._functions, moved[both]))
        shape, a = self._deformed(u), self._slopes_now(u)
        b = np.einsum("nbi,ni->nb", a, shape.d)
        m11, m12, m22 = (np.einsum("ni,ni->n", a[:, i], a[:, j]) for i, j in ((0, 0), (0, 1), (1, 1)))
        second = (m11 * b[:, 1] - m12 * b[:, 0]) / np.sqrt(m11 * (m11 * m22 - m12**2))
        return np.column_stack([b[:, 0] / np.sqrt(m11), second]) - self._start_slip

    def _slip_derivatives(self, u: np.ndarray, points: np.ndarray, d: np.ndarray, second: bool) -> tuple[np.ndarray, np.ndarray | None]:
        """First (n, 2, 9) and second (n, 2, 9, 9) derivatives of the two slides by ``d``, ``a1`` and ``a2``, with large deformation."""
        q = np.concatenate([d[:, None], self._slopes_now(u, points)], axis=1)
        b1, b2, m11, m12, m22 = (_Jet.dot(q, i, j, second) for i, j in ((1, 0), (2, 0), (1, 1), (1, 2), (2, 2)))
        slides = b1 * m11.over_root(), (m11 * b2 - m12 * b1) * (m11 * (m11 * m22 - m12 * m12)).over_root()
        return np.stack([s.first for s in slides], axis=1), np.stack([s.second for s in slides], axis=1) if second else None

    def first_state(self, u: np.ndarray, elastic: np.ndarray | None = None) -> FrictionState | None:
        """The state at the start of a run at the displacement ``u``, None for a set without friction.

        ``elastic`` (n_points, 2) is the elastic slip of a stopped run; without it no point carries shear. A value that was rounded when
        it was stored can lie above the limit of its point: it is shortened to the limit, else a sliding point would go on as sliding
        when the movement turns round."""
        if not self.has_friction:
            return None
        gap = self.gap(u)
        kept = np.zeros((self.n_points, 2))
        if elastic is not None:
            given = np.asarray(elastic, dtype=np.float64)
            if given.shape != kept.shape or not np.isfinite(given).all():
                raise InputError(f"the elastic slip of the contacts must hold {kept.shape} finite values, got shape {given.shape}", code=STATE_MISSING,
                                 hint="continue only with the state of a run with the same contacts")
            i = self._rough
            most = self.friction[i] * self.pressure(gap)[i] / self.stick_stiffness[i]
            size = np.linalg.norm(given[i], axis=1)
            kept[i] = given[i]
            over = size > most
            kept[i[over]] *= (most[over] / size[over])[:, None]
        return FrictionState(kept, self._slips(u), gap, np.zeros(self.n_points, dtype=bool))

    def _law(self, u: np.ndarray, gap: np.ndarray, state: FrictionState) -> _Law:
        """Shear and state of the points with friction at a trial displacement."""
        i = self._rough
        g, before, stiff = gap[i], state.gap[i], self.stick_stiffness[i]
        pressure = self.pressure(gap)[i]
        closed, limit = pressure > 0.0, self.friction[i] * pressure
        share, slope = np.ones(i.size), np.zeros(i.size)
        new = closed & (before > 0.0)
        share[new] = -g[new] / (before[new] - g[new])
        slope[new] = -before[new] / (before[new] - g[new]) ** 2
        move = self._slips(u)[i] - state.slip[i]
        trial = state.elastic[i] + share[:, None] * move
        size = np.linalg.norm(trial, axis=1)
        sliding = closed & (stiff * size > limit * (1.0 + LIMIT_TOL))
        shear, way = np.where(closed[:, None], stiff[:, None] * trial, 0.0), np.zeros_like(trial)
        way[sliding] = trial[sliding] / size[sliding, None]
        shear[sliding] = limit[sliding, None] * way[sliding]
        return _Law(closed, sliding, shear, way, size, limit, share, slope, move)

    def advance(self, u: np.ndarray, state: FrictionState | None) -> FrictionState | None:
        """The state after an increment that started from ``state`` and was accepted at ``u``. ``state`` is not changed."""
        if state is None:
            return None
        gap = self.gap(u)
        law = self._law(u, gap, state)
        elastic, sliding = np.zeros((self.n_points, 2)), np.zeros(self.n_points, dtype=bool)
        elastic[self._rough] = law.shear / self.stick_stiffness[self._rough, None]
        sliding[self._rough] = law.sliding
        return FrictionState(elastic, self._slips(u), gap, sliding)

    def _friction_force(self, u: np.ndarray, d: np.ndarray, points: np.ndarray, share: np.ndarray) -> np.ndarray:
        """``sum share_i ds_i/du`` (n_dof,) for the two forces ``share`` (N) along the face at the ``points``."""
        if not self.finite:
            across = np.einsum("ni,nij->nj", share, self._along[points])
            nodal = self._functions[points][:, :, None] * across[:, None, :]
        else:
            first, _ = self._slip_derivatives(u, points, d[points], False)
            nodal = np.einsum("ni,niaj,nab->nbj", share, first.reshape(-1, 2, 3, 3), self._maps[points], optimize=True)
        return np.bincount(self._dofs[points].ravel(), weights=nodal.ravel(), minlength=self.mesh.n_dof)

    def _add_friction_stiffness(self, out: np.ndarray, u: np.ndarray, shape: _Shape, law: _Law, on: np.ndarray) -> None:
        """Add the derivative of the friction force to the entries ``out`` (n_blocks, 9). ``on`` (bool per point with friction) are those that take
        part; one that is open only helps to close a gap and gets the stick stiffness."""
        chosen = np.flatnonzero(on)
        for start in range(0, chosen.size, CHUNK_POINTS):
            k = chosen[start : start + CHUNK_POINTS]
            i, way, sliding = self._rough[k], law.way[k], law.sliding[k]
            stick = np.eye(2)[None] * self.stick_stiffness[i, None, None]
            slide = np.divide(law.limit[k], law.size[k], out=np.zeros(len(k)), where=sliding)[:, None, None] * (np.eye(2) - np.einsum("ni,nj->nij", way, way))
            by_slip = np.where(sliding[:, None, None], slide, stick)
            by_gap = law.share_slope[k, None] * np.einsum("nij,nj->ni", by_slip, law.move[k])
            by_gap -= (self.friction[i] * self.stiffness[i])[:, None] * way  # the limit follows the pressure; ``way`` is zero at a point that sticks
            by_gap[~law.closed[k]] = 0.0
            by_slip = np.where(law.closed[k], law.share[k], 1.0)[:, None, None] * by_slip
            if self.finite:
                gap1, _ = self._derivatives(u, i, shape.d[i], False)
                slip1, slip2 = self._slip_derivatives(u, i, shape.d[i], True)
                gap1 = gap1.reshape(-1, 9)
            else:
                gap1, slip1 = self.normal[i], self._along[i]
            core = np.einsum("nia,nij,njb->nab", slip1, by_slip, slip1, optimize=True) + np.einsum("nia,ni,nb->nab", slip1, by_gap, gap1, optimize=True)
            if self.finite:
                core += np.einsum("ni,niab->nab", law.shear[k], slip2)
            core *= self.weight[i, None, None]
            if self.finite:
                left = np.einsum("nac,najbk->ncjbk", self._maps[i], core.reshape(-1, 3, 3, 3, 3))
                ke = np.einsum("ncjbk,nbd->ncjdk", left, self._maps[i])
            else:
                ke = np.einsum("nc,njk,nd->ncjdk", self._functions[i], core, self._functions[i], optimize=True)
            self._add_blocks(out, i, ke)

    # ------------------------------------------------------------------ stiffness
    @property
    def pattern(self) -> _NodePattern:
        """The pairs of nodes that can be coupled, made once."""
        if self._pattern is None:
            n = self.mesh.n_nodes
            new = np.r_[True, (self._facet[1:] != self._facet[:-1]) | (self._other[1:] != self._other[:-1]) | (self.owner[1:] != self.owner[:-1])]
            self._pair = np.cumsum(new) - 1
            nodes = np.concatenate([self.nodes[new], self.other_nodes[new]], axis=1)
            keys, slots = np.unique((nodes[:, :, None] * n + nodes[:, None, :]).ravel(), return_inverse=True)
            indptr = np.concatenate([[0], np.cumsum(np.bincount(keys // n, minlength=n))])
            self._pattern = _NodePattern(indptr.astype(np.int32), (keys % n).astype(np.int32), slots.reshape(-1, 144), n)
        return self._pattern

    def _stiffness(self, u: np.ndarray, shape: _Shape, pressure: np.ndarray, on: np.ndarray, law: _Law | None = None) -> np.ndarray:
        """The blocks (n_blocks, 3, 3) of the points ``on``. ``pressure`` is that of the law: it is zero at a point that only helps. The part of
        the friction is added after that of the pressure, whose arithmetic it does not touch."""
        pattern = self.pattern
        out = np.zeros((pattern.indices.size, 9))
        for start in range(0, on.size, CHUNK_POINTS):
            i = on[start : start + CHUNK_POINTS]
            stiff = self.weight[i] * self.stiffness[i]
            if self.finite:
                first, second = self._derivatives(u, i, shape.d[i], True)
                core = stiff[:, None, None, None, None] * np.einsum("naj,nbk->najbk", first, first)
                core -= (self.weight[i] * pressure[i])[:, None, None, None, None] * second
                m = self._maps[i]
                left = np.einsum("nac,najbk->ncjbk", m, core)
                ke = np.einsum("ncjbk,nbd->ncjdk", left, m)
            else:
                row = self._functions[i][:, :, None] * self.normal[i][:, None, :]
                ke = np.einsum("n,ncj,ndk->ncjdk", stiff, row, row, optimize=True)
            self._add_blocks(out, i, ke)
        if law is not None:
            taken = np.zeros(self.n_points, dtype=bool)
            taken[on] = True
            self._add_friction_stiffness(out, u, shape, law, taken[self._rough])
        return out.reshape(-1, 3, 3)

    def _add_blocks(self, out: np.ndarray, i: np.ndarray, ke: np.ndarray) -> None:
        """Add the matrices ``ke`` (n, 12, 3, 12, 3) of the points ``i`` (rising) to the entries ``out`` (n_blocks, 9) of the pattern."""
        pair = self._pair[i]
        first_of = np.flatnonzero(np.r_[True, pair[1:] != pair[:-1]])  # points are sorted by pair
        ke = np.add.reduceat(ke, first_of, axis=0).transpose(0, 1, 3, 2, 4).reshape(-1, 9)
        slots = self.pattern.slots[pair[first_of]].ravel()
        for k in range(9):
            out[:, k] += np.bincount(slots, weights=ke[:, k], minlength=len(out))

    # ------------------------------------------------------------------ the first touch
    def _free_with(self, on: np.ndarray) -> bool:
        """Whether supports, ties and the points ``on`` together leave a rigid motion free."""
        if self._loose is None:
            return False
        return bool(np.linalg.eigvalsh(self._holding(on))[0] < CLOSING_RANK_TOL * self._loose_scale)

    def _holding(self, on: np.ndarray) -> np.ndarray:
        """How the points ``on`` together resist the loose motions, (m, m). A closed point with friction counts as sticking, whatever it does:
        a body that slides has not lost contact."""
        rows = self._loose[on]
        holding = rows.T @ rows
        if self._loose_along is not None:
            along = self._loose_along[on].reshape(-1, rows.shape[1])
            holding = holding + along.T @ along
        return holding

    def _helpers(self, gap: np.ndarray, closed: np.ndarray) -> np.ndarray:
        """The open points that are treated as closed in the linear solve (bool per point)."""
        helps = np.zeros(self.n_points, dtype=bool)
        if not self._free_with(closed):
            return helps

        def band(k: int) -> None:
            mine = slice(self._ranges[k], self._ranges[k + 1])
            is_open = ~closed[mine]
            if is_open.any():
                helps[mine] = is_open & (gap[mine] <= gap[mine][is_open].min() + self._band[k])

        touching = [bool(closed[self._ranges[k] : self._ranges[k + 1]].any()) for k in range(len(self.plans))]
        for k, touches in enumerate(touching):
            if not touches:
                band(k)
        if self._free_with(closed | helps):  # the closed points of a contact are too few to hold what it must hold
            for k, touches in enumerate(touching):
                if touches:
                    band(k)
        return helps

    def lost(self, closed: np.ndarray) -> tuple[str, ...]:
        """The motions of bodies that contact alone holds and has let go: free with the points ``closed``, while a contact has none.
        Empty when nothing is lost."""
        apart = [not closed[self._ranges[k] : self._ranges[k + 1]].any() for k in range(len(self.plans))]
        if not any(apart) or not self._free_with(closed):
            return ()
        size, along = np.linalg.eigh(self._holding(closed))
        return self._pieces.describe(along[:, size < CLOSING_RANK_TOL * self._loose_scale].T @ self._null)

    # ------------------------------------------------------------------ sliding away
    def _friction_work(self, u: np.ndarray, state: FrictionState, out_of_balance: np.ndarray) -> _FrictionWork:
        """What the friction at ``u`` does and could do on the loose motions."""
        gap = self.gap(u)
        law, i, weight = self._law(u, gap, state), self._rough, self.weight[self._rough]
        rest = np.asarray(self._pieces.motions.T @ np.asarray(out_of_balance, dtype=np.float64).reshape(-1)) @ self._null.T
        loads = np.einsum("n,ni,niq->q", weight, law.shear, self._loose_along[i], optimize=True) - rest
        return _FrictionWork(loads, self._loose_along[i], weight * law.limit, self.weight * self.pressure(gap))

    def _share(self, work: _FrictionWork, gliding: np.ndarray, *, left: np.ndarray | None = None, idle: np.ndarray | None = None) -> _Share | None:
        """The largest share over the motions ``gliding`` (combinations of the loose ones), or None when it has no value.

        ``left`` (bool per point) are pressing points that the motion may leave: the work of their pressure is then no work of friction. The
        friction at the points ``idle`` counts for nothing."""
        loads = work.loads if left is None else work.loads - work.push[left] @ self._loose[left]
        holds = work.holds if idle is None else np.where(idle[self._rough], 0.0, work.holds)
        loads = loads @ gliding.T
        if not len(gliding) or not np.isfinite(loads).all():
            return None
        low, motion, high = share_bounds(loads, work.moves @ gliding.T, holds)
        if not math.isfinite(low):
            return None
        if math.isfinite(high) and high - low > SHARE_UNSURE * high:
            log.warning("the share of the friction limit is known only to lie between %.5g and %.5g", low, high)
        return _Share(low, motion @ gliding, high if math.isfinite(high) else low)

    def _whole_share(self, u: np.ndarray, state: FrictionState | None, out_of_balance: np.ndarray) -> _Share | None:
        if state is None or self._loose_along is None or not len(self._gliding):
            return None
        return self._share(self._friction_work(u, state, out_of_balance), self._gliding)

    def sliding_share(self, u: np.ndarray, state: FrictionState | None, out_of_balance: np.ndarray) -> float | None:
        """The share of the friction limit that the loads use, taken over the rigid motions that supports, ties and the pressure of ALL points
        leave free: the largest ratio of the work of the loads to the work that friction can take up with the pressures at ``u``.

        ``out_of_balance`` (n_dof,) is the internal minus the external force in global axes: the loads are what friction carries less that.
        At 1 or more no equilibrium exists with those pressures. One over the share is a guide to the reserve and no safety factor: a load that
        tilts a body changes the pressures as it grows. None when friction alone holds no motion, before ``link``, or when nothing presses.
        ``state`` is that of the start of the increment, or the one ``advance`` returned for ``u``."""
        found = self._whole_share(u, state, out_of_balance)
        return None if found is None else found.low

    def sliding_bounds(self, u: np.ndarray, state: FrictionState | None, out_of_balance: np.ndarray) -> tuple[float, float] | None:
        """``sliding_share`` and the number that no motion exceeds. The two agree to about 1e-7 except in hard cases."""
        found = self._whole_share(u, state, out_of_balance)
        return None if found is None else (found.low, found.high)

    def share_beside_open(self, u: np.ndarray, state: FrictionState | None, out_of_balance: np.ndarray) -> BesideOpen | None:
        """``sliding_share`` without the points that do not stop the body: those that are open at ``u``, whatever contact they belong to, and
        those that press but lie behind it. None when neither gives a motion more, or when the share has no value.

        ``sliding_share`` counts what an open point would hold as held. The body must slide there first, and nothing but friction stops it. One
        contact can name the base a body stands on and a stop that it does not touch, so the points are judged and not whole contacts.

        A pressing point only pushes. A stop behind a body, with a little pressure left from the pressing, resists a push away from it by
        nothing, and its own force pushes the body along: that force is taken off the loads, which leaves those from outside."""
        if state is None or self._loose_along is None:
            return None
        pressed = self.pressure(self.gap(u)) > 0.0
        if not pressed.any():
            return None
        work, gliding = self._friction_work(u, state, out_of_balance), self._left_by_pressure(pressed)
        whole = self._share(work, self._gliding)
        best, left = None, np.zeros(self.n_points, dtype=bool)
        if len(gliding) > len(self._gliding):
            best = self._share(work, gliding)
        found, points = self._share_leaving(work, pressed, len(gliding))
        # a share that is no more than what the points hold anyway says nothing of a stop behind
        if found is not None and found.low > max(0.0 if other is None else other.low for other in (whole, best)) + SHARE_UNSURE:
            best, left = found, points
            gliding = self._left_by_pressure(pressed & ~left)
        if best is None:
            return None
        weight = np.sqrt(self.weight / np.bincount(self.owner, weights=self.weight)[self.owner])
        across = self._loose @ best.motion
        holds = np.where(pressed, 0.0, weight) * np.linalg.norm(self._loose @ gliding.T, axis=1)
        closes = np.where(~pressed & (across < -IN_THE_WAY * self._speed(best.motion)), weight, 0.0)

        def some(size: np.ndarray) -> tuple[int, ...]:
            return tuple(int(plan.index) for plan, a, b in zip(self.plans, self._ranges, self._ranges[1:], strict=False)
                         if np.linalg.norm(size[a:b]) > FREE_MOTION_TOL)

        return BesideOpen(best.low, best.motion, some(holds), some(closes), some(np.where(left, weight, 0.0)), best.high)

    def _speed(self, motion: np.ndarray) -> float:
        """The largest movement of any node in a motion (on the loose motions)."""
        return float(np.linalg.norm(np.asarray(self._pieces.motions @ (motion @ self._null)).reshape(-1, 3), axis=1).max())

    def _faces(self) -> np.ndarray:
        """A number for every point: the contact and the two CAD faces it lies between. One contact can name a base and a stop."""
        if self._face_of is None:
            face = self.mesh.tri_face
            self._face_of = np.unique(np.column_stack([self.owner, face[self._facet], face[self._other]]), axis=0, return_inverse=True)[1].reshape(-1)
        return self._face_of

    def _share_leaving(self, work: _FrictionWork, pressed: np.ndarray, n_gliding: int) -> tuple[_Share | None, np.ndarray]:
        """The largest share over motions that leave some of the faces that press, and the points of those faces (bool).

        The faces that are kept hold both ways, as in ``sliding_share``; those that may be left must not be pressed closer. Where the best motion
        does press one closer, the point it closes most is held, and the best motion is looked for again. Every share found that way belongs to a
        motion that the points allow, so none is too large."""
        none = np.zeros(self.n_points, dtype=bool)
        faces = self._faces()
        groups = [faces == k for k in np.unique(faces[pressed])]
        if len(groups) < 2:  # nothing would press
            return None, none
        best, points = None, none
        choices = itertools.chain.from_iterable(itertools.combinations(range(len(groups)), k) for k in range(1, len(groups)))
        for tried, chosen in enumerate(choices):
            if tried == FACES_LEFT:
                log.info("only %d choices of faces that a body could leave were looked at", FACES_LEFT)
                break
            left = pressed & np.any([groups[k] for k in chosen], axis=0)
            if len(self._left_by_pressure(pressed & ~left)) <= n_gliding:
                continue
            found = self._leaving(work, pressed & ~left, left, None)
            if found is None or (best is not None and found.low <= best.low):
                continue
            away = [groups[k] & left for k in chosen if self._opening(found.motion, groups[k] & left).max() > IN_THE_WAY]
            whole = [points for points in away if self._opening(found.motion, points).min() > IN_THE_WAY]
            if any((self.friction[points] > 0.0).any() for points in whole):  # friction at a face that opens as a whole is gone with the first movement
                less = self._leaving(work, pressed & ~left, left, np.any(whole, axis=0))
                if less is not None and all(self._opening(less.motion, points).min() > IN_THE_WAY for points in whole):
                    found = less
            if away:
                best, points = found, np.any(away, axis=0)
        return best, points

    def _opening(self, motion: np.ndarray, points: np.ndarray) -> np.ndarray:
        """How fast a motion opens the points, over the largest movement in it."""
        return self._loose[points] @ motion / self._speed(motion)

    def _leaving(self, work: _FrictionWork, held: np.ndarray, left: np.ndarray, idle: np.ndarray | None) -> _Share | None:
        """The largest share over motions along the faces of the points ``held`` that press none of the points ``left`` closer."""
        gliding = self._left_by_pressure(held)
        rows = self._loose[left]
        while len(gliding):
            found = self._share(work, gliding, left=left, idle=idle)
            if found is None:
                return None
            across = rows @ found.motion
            at = int(across.argmin())
            if across[at] >= -1e-9 * self._speed(found.motion):
                return found
            gliding = np.linalg.svd((rows[at] @ gliding.T)[None], full_matrices=True)[2][1:] @ gliding
        return None

    def _left_by_pressure(self, on: np.ndarray | None = None) -> np.ndarray:
        """The loose motions, as orthonormal combinations (rows), that the pressure of the points ``on`` (None: all) does not resist."""
        total = np.bincount(self.owner, weights=self.weight)
        rows = self._loose * np.sqrt(self.weight / total[self.owner])[:, None]
        _, s, vh = np.linalg.svd(np.linalg.qr(rows if on is None else rows[on], mode="r"), full_matrices=True)
        return vh[int((s > FREE_MOTION_TOL).sum()):]

    def judge_stop(self, u: np.ndarray, state: FrictionState | None, out_of_balance: np.ndarray, applied: np.ndarray) -> StopJudgement:
        """Whether a run that found no equilibrium lost a body to sliding. ``u`` is its best iterate, ``applied`` (n_dof,) the loads there.

        Two questions. Could any pressures at the points, with friction inside its limit, balance the loads on the motions that supports and
        ties leave free? If not, but with a very large coefficient they could, a body slides; if not even then, the loads tip it over or lift it.
        If they could, the pressures of the iterate decide by ``sliding_share``. The first question does not depend on how good the iterate is.

        Where the share is larger with the open points left out, that one and its motion are told. It decides only when no open contact is in
        the way: a body that a stop will catch does not slide away."""
        if self._loose_along is None or not self.has_friction:
            return StopJudgement(False, False)
        whole, beside = self._whole_share(u, state, out_of_balance), self.share_beside_open(u, state, out_of_balance)
        none = np.zeros(self._null.shape[0])
        share, motion, most, caught = (None, none, 0.0, ()) if whole is None else (whole.low, whole.motion, whole.high, ())
        # the motion of the whole share meets no open contact, so an open one elsewhere must not take its place
        if beside is not None and beside.share > (share or 0.0) and not (most >= SLIDING_SHARE and beside.in_the_way):
            share, motion, most, caught = beside.share, beside.motion, beside.bound, beside.in_the_way
        loads = np.asarray(self._pieces.motions.T @ np.asarray(applied, dtype=np.float64).reshape(-1)) @ self._null.T
        rest, left = balance_rest(loads, self._loose, self._loose_along, self.friction)
        with_more, left_with_more = balance_rest(loads, self._loose, self._loose_along, np.where(self.friction > 0.0, BALANCE_COEFFICIENT, 0.0))
        tips = rest > BALANCE_TOL and with_more > BALANCE_TOL
        proven = rest > BALANCE_TOL and not tips
        # by the bound from above, but no farther than the two agree in all but broken cases: a share that is not known names no stop
        reached = share is not None and min(most, share * (1.0 + SHARE_UNSURE)) >= SLIDING_SHARE
        by_share = reached and not caught  # else its motion is not the one that the loads drive
        slides = proven or (not tips and by_share)
        stopped = () if slides or tips or not reached else caught
        driven = left_with_more if tips else motion if by_share or stopped or not left.any() else left
        words = self._pieces.describe_one(driven @ self._null) if slides or tips or stopped else ()
        return StopJudgement(slides, tips, words, share, rest, with_more, proven, stopped)

    # ------------------------------------------------------------------ the evaluation
    def evaluate(self, u: np.ndarray, *, tangent: bool, closing: bool = False, state: FrictionState | None = None) -> ContactEvaluation:
        """Force, and with ``tangent`` the stiffness, at a displacement in global axes.

        ``closing`` allows the help for the first touch; it is used only while supports, ties and closed points leave a rigid
        motion free. That needs ``link``, which says what the supports hold.

        With friction ``state`` is that of the start of the increment. It is read and never changed. Without it the increment starts
        from the undeformed bodies."""
        t0 = time.perf_counter()
        shape = self._deformed(u)
        pressure = self.pressure(shape.gap)
        closed = pressure > 0.0
        out = ContactEvaluation(self._force(u, shape, self.weight * pressure), closed)
        law = None
        if self.has_friction:
            law = self._law(u, shape.gap, self.first_state(np.zeros(self.mesh.n_dof)) if state is None else state)
            on = np.flatnonzero(law.closed)
            points = self._rough[on]
            out.force = out.force + self._friction_force(u, shape.d, points, self.weight[points, None] * law.shear[on])
            out.sliding = np.zeros(self.n_points, dtype=bool)
            out.sliding[self._rough] = law.sliding
        if tangent:
            on = closed
            if closing:
                helps = self._helpers(shape.gap, closed)
                if helps.any():
                    on = closed | helps
                    out.closing_force = self._force(u, shape, np.where(helps, -self.weight * self.stiffness * shape.gap, 0.0))
                    self.closing_evaluations += 1
            out.blocks, out.pattern = self._stiffness(u, shape, pressure, np.flatnonzero(on), law), self.pattern
        self.seconds += time.perf_counter() - t0
        return out

    # ------------------------------------------------------------------ what is reported
    def _slip(self, shape: _Shape) -> np.ndarray:
        """How far every point has moved along the other side since the start (m)."""
        return np.linalg.norm(shape.d - np.einsum("ni,ni->n", shape.d, shape.normal)[:, None] * shape.normal, axis=1)

    def _area_ratio(self, u: np.ndarray) -> np.ndarray:
        """Present over first area of the following side at every point (1 with small deformation)."""
        if not self.finite:
            return np.ones(self.n_points)
        return _unit_normals(self._slopes, self._places(u)[self.nodes])[1] / self._first_stretch

    def _averages(self, values: np.ndarray, area: np.ndarray, points: slice) -> np.ndarray:
        """Weighted means at the nodes (n_nodes,): ``sum w Nm v / sum w Nm area``, NaN where no points lie."""
        nodes, w = self.nodes[points].ravel(), self.weight[points]
        functions = self.shape[points] @ ties.TRI6_MODIFY.T
        n = self.mesh.n_nodes
        cover = np.bincount(nodes, weights=(functions * w[:, None]).ravel(), minlength=n)
        below = np.bincount(nodes, weights=(functions * (w * area[points])[:, None]).ravel(), minlength=n)
        above = np.bincount(nodes, weights=(functions * (w * values[points])[:, None]).ravel(), minlength=n)
        facets = np.unique(self._facet[points])
        whole = np.zeros(n)
        np.add.at(whole, self.mesh.tris[facets], self.mesh.tri_areas_normals(facets)[0][:, None] * np.array([2, 2, 2, 3, 3, 3]) / 15.0)
        has = cover > COVER_SHARE * np.maximum(whole, np.finfo(float).tiny)
        out = np.full(n, np.nan)
        out[has] = above[has] / below[has]
        return out

    @cached_property
    def _own_places(self) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """The nodes of the following sides, once per contact: the node, a point next to it, and the values (n, 6) and slopes (n, 6, 2) of
        the functions of that point's other facet at the place closest to the node. A node without a clear closest place is left out."""
        x, nodes = self.mesh.nodes, self.nodes.ravel()
        away = np.linalg.norm(x[self.nodes] - np.einsum("na,nai->ni", self.shape, x[self.nodes])[:, None], axis=2).ravel()
        owner = np.repeat(self.owner, self.nodes.shape[1])
        order = np.lexsort((away, owner, nodes))
        first = order[np.r_[True, (np.diff(nodes[order]) != 0) | (np.diff(owner[order]) != 0)]]
        node, point = nodes[first], first // self.nodes.shape[1]
        at, found = _closest(x[self.other_nodes[point]], x[node], self._at_other[point])
        return node[found], point[found], tri6_shape(at[found]), tri6_grad(at[found])

    def _apart(self, u: np.ndarray, gap: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """The nodes of the following sides, the position of their contact, and whether each is itself farther open than the largest
        overlap of that contact. ``gap`` is that of the points."""
        node, point, shape, slopes = self._own_places
        x = self._places(u)
        other = x[self.other_nodes[point]]
        normal = _unit_normals(slopes, other if self.finite else self.mesh.nodes[self.other_nodes[point]])[0]
        own = np.einsum("ni,ni->n", x[node] - np.einsum("na,nai->ni", shape, other), normal)
        deepest = np.array([max(0.0, -float(gap[a:b].min())) for a, b in zip(self._ranges, self._ranges[1:], strict=False)])
        return node, self.owner[point], own > deepest[self.owner[point]]

    def _shown_pressure(self, pressure: np.ndarray, area: np.ndarray, points: slice, apart: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """The nodal pressure that is reported (n_nodes,) and the plain mean behind it, NaN where no points lie. ``pressure`` is that of all points.

        Not below zero, and zero at the nodes ``apart``. But a facet that presses keeps the mean at its nodes when none of the others shows a
        pressure: curved faces under a light load touch inside their facets, with every node open."""
        mean = self._averages(pressure, area, points)
        shown = np.maximum(mean, 0.0)
        drop = np.zeros(shown.size, dtype=bool)
        drop[apart] = True
        nodes = self.mesh.tris[np.unique(self._facet[points][pressure[points] > 0.0])]
        seen = ~drop & (np.nan_to_num(shown) > 0.0)
        drop[nodes[~seen[nodes].any(axis=1)]] = False
        shown[drop] = 0.0
        return shown, mean

    def _unit_vectors(self, u: np.ndarray) -> np.ndarray:
        """The two unit vectors (n_points, 2, 3) of the slides on the deformed bodies, global axes."""
        if not self.finite:
            return self._along
        first = self._slopes_now(u)[:, 0]
        first = first / np.linalg.norm(first, axis=1)[:, None]
        return np.stack([first, np.cross(self._deformed(u).normal, first)], axis=1)

    def _friction_fields(self, u: np.ndarray, state: FrictionState, pressure: np.ndarray) -> dict[str, np.ndarray]:
        """``contact_shear`` and ``contact_slip`` at the nodes. ``pressure`` is the nodal one."""
        vectors, everything = self._unit_vectors(u), slice(None)
        shear = -np.einsum("ni,nij->nj", state.elastic * self.stick_stiffness[:, None], vectors)  # on the following side: against its slide
        slip = np.einsum("ni,nij->nj", self._slips(u), vectors)
        area = self._area_ratio(u)
        shear = np.column_stack([self._averages(shear[:, k], area, everything) for k in range(3)])
        shear[pressure == 0.0] = 0.0
        return {"contact_shear": shear, "contact_slip": np.column_stack([self._averages(slip[:, k], np.ones(self.n_points), everything) for k in range(3)])}

    def fields(self, u: np.ndarray, state: FrictionState | None = None) -> dict[str, np.ndarray]:
        """``contact_pressure`` (Pa, force per present area) and ``contact_opening`` (m, negative where the sides overlap) at the nodes
        of the following sides, (n_nodes,). NaN ("no value") at all other nodes, as in results read from CalculiX.

        Both are weighted means over the facets around a node, not values at the node. Where the pressure varies they are right to first
        order in the size of a facet: a pressure that grows by 60 % over 3 or 4 facets is off by up to 5 % at the rim, while the points
        have it exactly (``max_point_pressure`` of ``report``). A mean that extends the slope to the node was measured: exact there, nearer
        on a ball on a block (centre -0.5 % instead of -1.7 %), but 1.6 times farther off on curved faces that fit each other, where the
        points scatter. The functions of the mean are negative on a part of a facet, so beside the edge of a closed part the mean of a
        pressure can come out below zero; contact never pulls, so it is reported as zero there. It is zero, too, at a node that is itself
        farther open than the largest overlap of its contact (the mean alone gave such nodes up to a quarter of the largest pressure, on
        domes that touch on a few facets), unless a facet around it presses and would show no pressure at any node.

        ``contact_pressure`` is there to be looked at and does not add up to the contact force: what is taken away at open nodes is missing.
        The plain mean adds up. ``pressure_force_share`` of ``report`` says how much of the force the field holds; take forces from ``report``.

        With friction and the ``state`` at ``u`` there are two more, (n_nodes, 3) in global axes: ``contact_shear`` (Pa, the shear traction that
        acts on the following side, per present area; zero where no pressure is reported) and ``contact_slip`` (m, the movement of the
        following side along the other one since the start, with the elastic part)."""
        gap, everything = self._deformed(u).gap, slice(None)
        nodes, _, apart = self._apart(u, gap)
        # a node of two contacts keeps what one of them presses on it
        pressure, _ = self._shown_pressure(self.pressure(gap), self._area_ratio(u), everything, np.setdiff1d(nodes[apart], nodes[~apart]))
        return {"contact_pressure": pressure,
                "contact_opening": self._averages(gap, np.ones(self.n_points), everything),
                **({} if state is None else self._friction_fields(u, state, pressure))}

    def _friction_row(self, u: np.ndarray, k: int, state: FrictionState, shape: _Shape, pressure: np.ndarray, ratio: np.ndarray) -> tuple[dict[str, Any], np.ndarray]:
        """What the report says of the friction of contact ``k``, and the nodal force (n_nodes, 3) of it, an internal force."""
        plan, mine = self.plans[k], slice(self._ranges[k], self._ranges[k + 1])
        weight, shear = self.weight[mine], state.elastic[mine] * plan.stick_stiffness
        size, closed, sliding = np.linalg.norm(shear, axis=1), pressure[mine] > 0.0, state.sliding[mine]
        nodal = self._friction_force(u, shape.d, np.arange(mine.start, mine.stop), weight[:, None] * shear).reshape(-1, 3)
        following, other = (-nodal[np.unique(nodes[mine])].sum(axis=0) for nodes in (self.nodes, self.other_nodes))
        a, b = (following, other) if plan.following == "a" else (other, following)
        area, most = weight * ratio[mine], plan.friction * float((weight * pressure[mine]).sum())
        return {
            "friction": float(plan.friction), "stick_stiffness": float(plan.stick_stiffness),
            "friction_force": a.tolist(), "friction_force_b": b.tolist(), "max_shear": float((size / ratio[mine]).max(initial=0.0)),
            "sticking_area": float(area[closed & ~sliding].sum()), "sliding_area": float(area[closed & sliding].sum()),
            "friction_used": float((weight * size).sum()) / most if most > 0.0 else 0.0,
            "max_elastic_slip": float(np.linalg.norm(state.elastic[mine], axis=1).max(initial=0.0)),
        }, nodal

    def report(self, u: np.ndarray, state: FrictionState | None = None) -> list[dict[str, Any]]:
        """One JSON-safe row per contact: what the two sides do to each other at this displacement.

        ``force`` is the force on side a (N, a vector), ``force_b`` the one on side b from the nodes of that side; they add up to zero.
        ``max_pressure`` is the largest nodal value of ``fields``, a mean over the facets around a node; ``max_point_pressure`` is the largest
        pressure at the points themselves, which misses no peak and also shows the scatter that ``roughness`` measures. ``roughness`` is the root mean square of the pressure at the
        points against the nodal values, over the mean pressure: above 0.25 the mesh is too coarse for the shape of the faces.
        ``pressure_force_share`` is what the nodal pressure times the area adds up to over the sum of the pressures at the points, both with the
        functions of the contact (the modified ones of the six-node facet, ``ties.TRI6_MODIFY``, and not the plain ones): 1 when all of it is shown, less where a contact is partly open (see ``fields``), and 1 for an open contact.

        With friction and the ``state`` at ``u`` the forces are those of pressure and friction together, and the row of a contact with a
        coefficient has more: ``friction_force`` and ``friction_force_b`` (N, on side a and b), ``max_shear`` (Pa, the largest at a point; on
        curved faces it scatters with the pressure there), ``sticking_area`` and ``sliding_area`` (m^2, what each closed point did when the increment
        ended), ``friction_used`` (the shear summed over the points over the sum of its limits: 1 where the whole face slides),
        ``max_elastic_slip`` (m), ``friction`` and ``stick_stiffness``.
        """
        shape = self._deformed(u)
        pressure, ratio, slip = self.pressure(shape.gap), self._area_ratio(u), self._slip(shape)
        out, far = [], self._apart(u, shape.gap)
        for k, plan in enumerate(self.plans):
            mine = slice(self._ranges[k], self._ranges[k + 1])
            closed = pressure[mine] > 0.0
            share = np.zeros(self.n_points)
            share[mine] = self.weight[mine] * pressure[mine]
            nodal = self._force(u, shape, share).reshape(-1, 3)
            rubbing: dict[str, Any] = {}
            if state is not None and plan.friction > 0.0:
                rubbing, by_friction = self._friction_row(u, k, state, shape, pressure, ratio)
                nodal = nodal + by_friction
            mean = np.where(closed, 1.0, 0.0) * self.weight[mine]
            following = -nodal[np.unique(self.nodes[mine])].sum(axis=0)  # an internal force: the bodies feel its opposite
            other = -nodal[np.unique(self.other_nodes[mine])].sum(axis=0)
            shown, nodes = self._shown_pressure(pressure, ratio, mine, far[0][(far[1] == k) & far[2]])
            nodal_max = np.nan_to_num(shown)
            true = pressure[mine] / ratio[mine]
            rough, relative, held = 0.0, slip[mine] / self._edge[mine], 1.0
            if closed.any():
                functions = self.shape[mine] @ ties.TRI6_MODIFY.T
                on_points = np.einsum("na,na->n", functions, nodal_max[self.nodes[mine]])
                held = float((self.weight[mine] * ratio[mine] * on_points).sum() / share[mine].sum())
                smooth = np.einsum("na,na->n", functions, np.nan_to_num(nodes[self.nodes[mine]]))
                average = float((mean * true).sum() / mean.sum())
                rough = math.sqrt(float((mean * (true - smooth) ** 2).sum() / mean.sum())) / average
            n_closed = int(closed.sum())
            a, b = (following, other) if plan.following == "a" else (other, following)
            out.append({
                "contact": int(plan.index), "force": a.tolist(), "force_b": b.tolist(),
                "max_pressure": float(nodal_max.max(initial=0.0)),
                "max_point_pressure": float(true.max(initial=0.0)),
                "max_overlap": float(max(0.0, -shape.gap[mine].min())), "min_gap": float(shape.gap[mine].min()),
                "closed_area": float((mean * ratio[mine]).sum()), "max_slip": float(slip[mine][closed].max(initial=0.0)),
                "slip_over_edge": float(relative[closed].max(initial=0.0)), "slip_limit": float(plan.slip_limit),
                "status": "open" if n_closed == 0 else "closed" if n_closed == closed.size else "partly closed",
                "stiffness": float(plan.stiffness), "following": plan.following, "n_points": int(closed.size), "n_closed": n_closed,
                "edge": float(plan.edge), "reach": float(plan.reach), "roughness": rough, "pressure_force_share": held, **rubbing,
            })
        return out

    def check(self, u: np.ndarray) -> None:
        """Refuse a displacement at which the points no longer say what touches what: ``contact_slid_too_far``, ``contact_reach_too_small``."""
        shape = self._deformed(u)
        closed = self.pressure(shape.gap) > 0.0
        if not closed.any():
            return
        far = np.where(closed, self.start_gap - REACH_SHARE * self._reach, -np.inf)
        at = int(far.argmax())
        if far[at] > 0.0:
            plan = self.plans[self.owner[at]]
            raise ConvergenceError(
                f"contact {plan.index}: a point that started {self.start_gap[at]:.3g} m away has closed, and only parts within the reach of "
                f"{plan.reach:.3g} m have a partner: its neighbours beyond would pass through the other side unseen", code=REACH,
                hint=f"raise nl_contact_reach above {plan.reach:.3g} m, by as much as the gap that closes",
                details={"contact": plan.index, "start_gap": float(self.start_gap[at]), "reach": plan.reach})
        slip = self._slip(shape)
        over = np.where(closed, slip / self._edge / self._slip_limit, 0.0)
        at = int(over.argmax())
        if over[at] > 1.0:
            plan = self.plans[self.owner[at]]
            ratio = float(slip[at] / self._edge[at])
            raise ConvergenceError(
                f"contact {plan.index}: the sides have slid {slip[at]:.3g} m along each other, {ratio:.4g} of an element edge there, and the limit is "
                f"{plan.slip_limit:g}: each point keeps the place it had on the other side at the start", code=SLID,
                hint="run the study on CalculiX, which finds the places again; or mesh the parts in their slid position; or, if the stress beside the "
                     f"contact does not matter, raise nl_contact_slip_limit (up to {SLIP_LIMIT_MAX:g})",
                details={"contact": plan.index, "slip": float(slip[at]), "slip_over_edge": ratio, "slip_limit": plan.slip_limit})

    def marks(self) -> list[dict[str, Any]]:
        """What a stored state must agree in to be continued with this set: JSON-safe, one entry per contact. Places are rounded, so
        that the last digits of another machine do not make another contact of the same one. A contact with friction names its coefficient and
        its stick stiffness too."""
        out = []
        for plan in self.plans:
            p, mark = plan.points, hashlib.sha256()
            for part in (p.facet, p.other, np.rint(p.at / PLACE_STEP), np.rint(p.at_other / PLACE_STEP)):
                mark.update(np.ascontiguousarray(part).astype("<i8").tobytes())
            out.append({"contact": int(plan.index), "following": plan.following, "stiffness": float(f"{plan.stiffness:.9g}"),
                        "reach": float(f"{plan.reach:.9g}"), "slip_limit": float(plan.slip_limit), "large_deformation": plan.finite,
                        "n_points": plan.n_points, "points": mark.hexdigest(),
                        **({"friction": float(f"{plan.friction:.9g}"), "stick_stiffness": float(f"{plan.stick_stiffness:.9g}")} if plan.friction > 0.0 else {})})
        return out

    # ------------------------------------------------------------------ what holds the bodies
    def _motions(self, fixed: np.ndarray, frame: NodalFrame | None, reduction: Reduction) -> tuple[FreeMotions, np.ndarray, np.ndarray]:
        """The free motions, those that supports and ties leave (m, 6 per piece), and the rows of the gaps on them (n_points, m).

        With friction the rows of the slides on them and the motions that friction alone holds are kept for the run (``_loose_along``, ``_gliding``)."""
        if self._pieces is None:
            self._pieces = _Pieces(self.mesh)
        pieces = self._pieces
        null = pieces.left_free(fixed, frame, reduction)
        self._loose_along, self._gliding = None, np.zeros((0, len(null)))
        if not len(null):
            return FreeMotions(friction=self.has_friction), null, np.zeros((self.n_points, 0))
        rows = np.asarray((self.gap_rows @ pieces.motions) @ null.T)
        total = np.bincount(self.owner, weights=self.weight)
        _, s, vh = np.linalg.svd(np.linalg.qr(rows * np.sqrt(self.weight / total[self.owner])[:, None], mode="r"), full_matrices=True)
        left = vh[int((s > FREE_MOTION_TOL).sum()):] @ null
        if not self.has_friction:
            return FreeMotions(pieces.describe(null), pieces.describe(left)), null, rows
        self._gliding, by_friction = vh[int((s > FREE_MOTION_TOL).sum()):], pieces.describe(left)
        at, along = np.repeat(np.arange(self.n_points), 36), np.zeros((self.n_points, 2, len(null)))
        for k in range(2):
            slides = sp.csr_array(((self._functions[:, :, None] * self._along[:, None, k]).ravel(), (at, self._dofs.ravel())), shape=(self.n_points, self.mesh.n_dof))
            along[:, k] = np.asarray((slides @ pieces.motions) @ null.T)
        along[self.friction == 0.0] = 0.0
        self._loose_along = along
        every = np.concatenate([rows[:, None], along], axis=1) * np.sqrt(self.weight / total[self.owner])[:, None, None]
        _, s, vh = np.linalg.svd(np.linalg.qr(every.reshape(-1, len(null)), mode="r"), full_matrices=True)
        free = pieces.describe(vh[int((s > FREE_MOTION_TOL).sum()):] @ null)
        return FreeMotions(pieces.describe(null), free, by_friction, True), null, rows

    def free_motions(self, constraints: Any) -> FreeMotions:
        """Which rigid motions the constraints leave free, and which of them are left with every point closed.

        ``constraints`` is the map of the supports, with the ties if there are any, made *without* the sliding contacts:
        ``build_constraints`` of the study without them, or ``build_tied_constraints(..., sliding_elsewhere=True)``. The answer says what
        is certainly free. A motion that only points which never close resist passes as held; the run then ends in ``contact_lost``.
        A contact with friction counts as sticking: a motion that it alone holds is in ``by_friction``, and the run can end in ``contact_slides``.
        """
        supports = supports_from_constraints(constraints, self.mesh.n_dof)
        free = np.setdiff1d(np.arange(self.mesh.n_dof), supports.fixed)
        return self._motions(supports.fixed, supports.frame, make_reduction(free, supports.fixed, supports))[0]

    def link(self, reduction: Reduction, frame: NodalFrame | None, base: Any) -> ContactLink:
        """Tie the set to the unknowns of a run. ``base`` is the ``SubPattern`` of the tangent on them. Raises ``contact_free_motion``."""
        motions, self._null, rows = self._motions(reduction.fixed, frame, reduction)
        if motions.problem is not None:
            raise motions.problem.error()
        self.closing_evaluations, self.seconds = 0, 0.0
        self._loose = rows if rows.shape[1] else None
        self._loose_scale = float(np.linalg.eigvalsh(self._holding(np.ones(self.n_points, dtype=bool)))[-1]) if rows.shape[1] else 0.0
        return ContactLink(self, motions, reduction, frame, base)


def _shortest_edges(mesh: Mesh, facets: np.ndarray) -> np.ndarray:
    x = mesh.nodes[mesh.tris[facets, :3]]
    return np.linalg.norm(x - x[:, [1, 2, 0]], axis=2).min(axis=1)


# --------------------------------------------------------------------------------------------- the driver's side
class ContactLink:
    """The contact on the unknowns of one run: the driver's axes and one sparsity pattern for tangent and contact together.

    The pattern is the union of the tangent on the unknowns (with a tie the reduced one, ``Tc^T K Tc``) and of everything that any
    pair of facets could add. ``join`` writes both into it, on the host or, for a CuPy matrix, on its card."""

    def __init__(self, contacts: ContactSet, motions: FreeMotions, reduction: Reduction, frame: NodalFrame | None, base: Any):
        self.contacts, self.motions, self.reduction, self.frame = contacts, motions, reduction, frame
        pattern = contacts.pattern
        n_dof = contacts.mesh.n_dof
        if frame is not None:
            where = np.full(frame.n_nodes, -1, dtype=np.int64)
            where[frame.nodes] = np.arange(frame.nodes.size)
            row, col = where[pattern.row], where[pattern.indices]
            left, right = np.flatnonzero(row >= 0), np.flatnonzero(col >= 0)
            self._turns = (left, frame.q[row[left]], right, frame.q[col[right]])
        # the entries of the blocks between free degrees of freedom, in the order of a CSR matrix on them
        number = np.full(n_dof, -1, dtype=np.int64)
        number[reduction.free] = np.arange(reduction.n_free)
        k = np.arange(3)
        rows = number[(3 * pattern.row[:, None, None] + k[None, :, None] + 0 * k[None, None, :]).ravel()]
        cols = number[(3 * pattern.indices.astype(np.int64)[:, None, None] + 0 * k[None, :, None] + k[None, None, :]).ravel()]
        taken = np.flatnonzero((rows >= 0) & (cols >= 0))
        self._take = taken[np.lexsort((cols[taken], rows[taken]))]
        n = reduction.n_free
        indptr = np.concatenate([[0], np.cumsum(np.bincount(rows[self._take], minlength=n))])
        self._own = sp.csr_array((np.ones(self._take.size), cols[self._take], indptr), shape=(n, n))
        added = self._own
        if reduction.tied:
            tc = _ones(reduction.matrix)
            added = _ones(_sorted(tc.T @ (self._own @ tc)))
            self._expand, self._restrict = reduction.matrix, sp.csr_array(reduction.matrix.T)
            self._added_keys = _keys(added, added.shape[1])
        _checked_entries(max(int(base.indices.size), int(added.nnz)))
        # one sum tells where both parts lie in the union: 1 marks a place of the tangent, 2 one of the contact
        whole = _sorted(sp.csr_array((np.ones(base.indices.size), base.indices, base.indptr), shape=base.shape) + 2.0 * added)
        marks = whole.data.astype(np.int64)
        self.n_entries = _checked_entries(int(whole.nnz))
        self._at_base, self._at_added = np.flatnonzero(marks & 1), np.flatnonzero(marks & 2)
        if self._at_base.size != base.indices.size or self._at_added.size != added.nnz:
            raise InputError("the parts of the tangent with contact do not fit its sparsity pattern", code="bad_contact_pattern")
        self.shape = base.shape
        self.indptr, self.indices = np.asarray(whole.indptr, dtype=np.int32), np.asarray(whole.indices, dtype=np.int32)
        self._card: tuple[int, Any] | None = None  # the pattern on a card

    def to_driver(self, ev: ContactEvaluation) -> ContactEvaluation:
        """The same evaluation in the driver's nodal axes."""
        if self.frame is None:
            return ev
        blocks = ev.blocks
        if blocks is not None:
            left, turn_left, right, turn_right = self._turns
            blocks = blocks.copy()
            blocks[left] = np.einsum("nki,nkj->nij", turn_left, blocks[left])
            blocks[right] = np.einsum("nik,nkj->nij", blocks[right], turn_right)
        return dataclasses.replace(ev, force=self.frame.to_local(ev.force), blocks=blocks,
                                   closing_force=None if ev.closing_force is None else self.frame.to_local(ev.closing_force))

    def _values(self, ev: ContactEvaluation) -> tuple[np.ndarray, np.ndarray]:
        """The entries of the contact on the unknowns and their places in the joined pattern."""
        own = ev.blocks.reshape(-1)[self._take]
        if not self.reduction.tied:
            return own, self._at_added
        k = sp.csr_array((own, self._own.indices, self._own.indptr), shape=self._own.shape)
        product = _sorted(self._restrict @ (k @ self._expand))
        return product.data, self._at_added[_find(self._added_keys, _keys(product, product.shape[1]))]

    def join(self, tangent: Any, ev: ContactEvaluation) -> Any:
        """Tangent plus contact as CSR with the one pattern of the run, where the tangent is: SciPy on the host, CuPy on a card."""
        values, places = self._values(ev)
        if not sp.issparse(tangent):
            return self._join_on_card(tangent, values, places)
        data = np.zeros(self.n_entries)
        data[self._at_base] = tangent.data
        data[places] += values
        out = sp.csr_matrix((data, self.indices, self.indptr), shape=self.shape)
        out.has_canonical_format = True  # sorted and without duplicates, by construction
        return out

    def _join_on_card(self, tangent: Any, values: np.ndarray, places: np.ndarray) -> Any:
        import cupy as cp
        import cupyx.scipy.sparse as csp

        device = int(tangent.data.device.id)
        with cp.cuda.Device(device):
            if self._card is None or self._card[0] != device:
                self._card = (device, tuple(cp.asarray(a) for a in (self._at_base, self.indices, self.indptr)))
            at_base, indices, indptr = self._card[1]
            data = cp.zeros(self.n_entries)
            data[at_base] = tangent.data
            data[cp.asarray(places)] += cp.asarray(values)
            out = csp.csr_matrix((data, indices, indptr), shape=self.shape)
            out.has_canonical_format = True
            return out

    def close(self) -> None:
        """Give back what is on the card."""
        self._card = None

    def summary(self, u: np.ndarray, state: FrictionState | None = None) -> dict[str, Any]:
        """What the summary of a run says about its contacts."""
        rows = self.contacts.report(u) if state is None else self.contacts.report(u, state)
        return {"contacts": rows, "held_by_contact": list(self.motions.without_contact), "n_points": self.contacts.n_points,
                "closing_evaluations": int(self.contacts.closing_evaluations), "tangent_entries": int(self.n_entries),
                "large_deformation": self.contacts.finite, "seconds": float(self.contacts.seconds),
                **({"held_by_friction": list(self.motions.by_friction)} if self.contacts.has_friction else {})}
