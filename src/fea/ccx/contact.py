"""CalculiX cards for the interactions between bodies: bonded, frictionless and frictional contact.

``contact_cards`` returns two texts: model-definition cards (surfaces, ties, surface interactions, contact
pairs), which must stand before the first ``*STEP``, and step cards (contact output requests and contact
controls). The model is referred to only through ``fea.ccx.names``; where one side of a contact has several
CAD faces a combined element-face surface is written here from the mesh (element number = index + 1, local
face k = ``S(k+1)``).

Choices, each from the CalculiX 2.24 manual and checked by ``tests/ccx/test_contact*.py``:

* ``bonded`` is a ``*TIE`` (multi-point constraints from the dependent nodes to the independent faces). ``ADJUST=NO``
  keeps CalculiX from moving nodes onto the other side, so a gap stays as it is, and ``POSITION TOLERANCE`` is the
  distance the in-house tie (``fea.fem.ties``) uses for the same study (``tie_tolerance``), so both tie the same nodes.
  A joint of which no node is that near is refused (``contact_gap``). Where a dependent node lies just
  beside the other side, the card names the nodes to tie and not the faces: given faces, CalculiX also ties nodes up to about
  0.4 % of a facet edge outside the outline of the other side, which ``POSITION TOLERANCE`` does not govern.
  It keeps a linear model linear. Measured on two blocks with meshes that do not match: displacements and
  the transmitted force are right to 0.4 %, but a uniform stress comes out between -17 % and +9 % at the
  interface. ``bonded_method="tied_contact"`` writes face-to-face penalty contact with
  ``PRESSURE-OVERCLOSURE=TIED`` instead, which reproduces the uniform stress to seven digits (the manual
  says the same in section 6.7.7) at the price of a nonlinear solution with a penalty-soft interface.
* ``frictionless`` and ``frictional`` are ``*CONTACT PAIR, TYPE=SURFACE TO SURFACE`` (face-to-face penalty).
  The manual advises against node-to-face contact for quadratic elements (golden rule 5); measured here on
  C3D10, node-to-face misses a uniform-pressure patch test by 17 % while face-to-face passes it to 1e-6.
* Pressure-overclosure is ``LINEAR`` with slope ``K = stiffness_factor * E / reference_length``. The manual
  says "5 to 50 times the E-modulus" (and defaults to 50), a number that carries the manual's length unit,
  the millimetre; decks here are SI, so the default reference length is 1 mm. ``E`` is the smaller Young's
  modulus of the two sides.
* The stick slope of friction is ``K / 100`` ("about 100 times smaller than the spring constant", 7.64).
* Dependent (slave) and independent (master) sides: see ``choose_dependent``.
* Contact needs separate nodes on the two bodies. Faces that share nodes are a conformal interface:
  for ``bonded`` nothing is written (shared nodes already bond the bodies); for contact it is an
  ``InputError``.

Options come from ``study.solver.extra`` (keys ``ccx_contact_*``, see ``ContactOptions``) or are passed in.
"""

from __future__ import annotations

import logging
import math
from collections.abc import Mapping
from dataclasses import dataclass, field, fields
from typing import Any, Literal

import numpy as np

from fea.ccx import names
from fea.ccx.refusal import Refusal, raise_first
from fea.core.errors import FeaError, InputError
from fea.core.materials import Material, get_material
from fea.core.mesh import Mesh
from fea.core.study import Contact, StudySpec, StudyType

# The description of a side and the dependent-side rule live in ``fea.fem.ties``, so that the in-house tie
# and the CalculiX cards choose alike; they are kept under their names here.
from fea.fem.ties import (  # noqa: F401 - the two tolerances are part of this module's surface
    AREA_TIE_TOL,
    MESH_TIE_TOL,
    NONLINEAR_PREFIX,
    ROUND_OFF_FACTOR,
    TOLERANCE_SLACK,
    TieOptions,
    _Side,
    _side,
    _tolerance,
    choose_dependent,
    supported_nodes,
)

log = logging.getLogger(__name__)

#: CalculiX reads a real from at most 20 characters and a line of at most 132.
MAX_FIELD_CHARS = 20
MAX_LINE_CHARS = 132
#: ``K = STIFFNESS_FACTOR * E / REFERENCE_LENGTH``: the manual's 50 (its default; 5 to 50 advised) per millimetre.
STIFFNESS_FACTOR = 50.0
REFERENCE_LENGTH = 1.0e-3  # m
#: Stick slope as a fraction of the normal stiffness (manual 7.64: about 100 times smaller).
STICK_SLOPE_RATIO = 0.01
#: A bonded dependent node counts as touching when a node of the other side is within this many
#: element edge lengths (of the other side).
TOUCH_FACTOR = 1.0
#: CalculiX defaults of ``*CONTROLS, PARAMETERS=CONTACT`` (manual 7.24): delcon, alea, kscalemax, itf2f.
CONTROLS_CONTACT_DEFAULTS = (0.001, 0.1, 100, 60)
#: Prefix of option keys in ``study.solver.extra``.
EXTRA_PREFIX = "ccx_contact_"
#: The key of the in-house tie for the same distance: it counts here too when ``ccx_contact_tie_position_tolerance`` is not given.
INHOUSE_TOLERANCE_KEY = f"{NONLINEAR_PREFIX}position_tolerance"
#: What an unresolved face selector is answered with.
_RESOLVE_HINT = "run fea.core.study.resolve_study before writing CalculiX cards"

ContactType = Literal["surface_to_surface", "node_to_surface", "mortar"]
_TYPE_TEXT = {"surface_to_surface": "SURFACE TO SURFACE", "node_to_surface": "NODE TO SURFACE", "mortar": "MORTAR"}
#: The contact types that run on this platform. ``mortar`` crashed both CalculiX 2.24 builds on the two-block test, so it
#: is refused unless ``allow_mortar`` (``solver.extra["ccx_contact_allow_mortar"]``) is set.
WORKING_TYPES = ("surface_to_surface", "node_to_surface")
MORTAR_OVERRIDE = "ccx_contact_allow_mortar"


@dataclass(frozen=True)
class ContactOptions:
    """Knobs of the contact formulation; every default is a suggestion the owner can change.

    Set them in ``study.solver.extra`` as ``ccx_contact_<field>`` or pass an instance.
    """

    #: Formulation of every contact pair in the deck (CalculiX allows only one type per deck). ``"mortar"`` is refused
    #: unless ``allow_mortar`` is set.
    type: ContactType = "surface_to_surface"
    #: Let ``type="mortar"`` through, for someone who wants to try it on a newer CalculiX build. It crashed both 2.24 builds
    #: on the two-block test of this platform, so it is off unless asked for.
    allow_mortar: bool = False
    #: ``"tie"``: ``*TIE`` constraints. ``"tied_contact"``: penalty contact with ``PRESSURE-OVERCLOSURE=TIED``.
    bonded_method: Literal["tie", "tied_contact"] = "tie"
    #: Slope of the linear pressure-overclosure curve in Pa/m; ``None`` = ``stiffness_factor * E / reference_length``.
    normal_stiffness: float | None = None
    stiffness_factor: float = STIFFNESS_FACTOR
    #: Length the stiffness factor refers to, in m; ``None`` = element edge length on the dependent side.
    reference_length: float | None = REFERENCE_LENGTH
    #: Stick slope of friction in Pa/m; ``None`` = ``stick_slope_ratio * K``.
    stick_slope: float | None = None
    stick_slope_ratio: float = STICK_SLOPE_RATIO
    #: ``*TIE, POSITION TOLERANCE`` in m; ``None`` = that of the in-house tie: ``solver.extra["nl_tie_position_tolerance"]``,
    #: else 2.5 % of the element edge length of the dependent side.
    tie_position_tolerance: float | None = None
    #: ``*CONTACT PAIR, ADJUST`` in m: dependent nodes closer than this are moved onto the other side. ``None`` = off.
    adjust: float | None = None
    #: Force which side is dependent for every contact: ``"a"`` or ``"b"``; ``None`` = ``choose_dependent``.
    dependent: Literal["a", "b"] | None = None
    #: ``*CONTROLS, PARAMETERS=CONTACT``; ``None`` keeps the CalculiX default of that entry.
    delcon: float | None = None
    alea: float | None = None
    kscalemax: int | None = None
    max_iterations: int | None = None
    #: Write ``*CONTACT FILE`` (CDIS, CSTR to the .frd) and ``*CONTACT PRINT`` force totals per pair.
    output: bool = True

    def __post_init__(self) -> None:
        if self.type not in _TYPE_TEXT:
            raise InputError(f"unknown contact type '{self.type}'", hint=f"choices: {', '.join(_TYPE_TEXT)}")
        if self.bonded_method not in ("tie", "tied_contact"):
            raise InputError(f"unknown bonded method '{self.bonded_method}'", hint="choices: tie, tied_contact")
        if not isinstance(self.allow_mortar, bool):
            raise InputError(f"contact option 'allow_mortar' must be true or false, got {self.allow_mortar!r}")
        for name in ("normal_stiffness", "stiffness_factor", "reference_length", "stick_slope", "stick_slope_ratio"):
            value = getattr(self, name)
            if value is not None and not (math.isfinite(value) and value > 0.0):
                raise InputError(f"contact option '{name}' must be positive, got {value}")
        for name in ("tie_position_tolerance", "adjust"):
            value = getattr(self, name)
            if value is not None and not (math.isfinite(value) and value >= 0.0):
                raise InputError(f"contact option '{name}' must not be negative, got {value}")
        if self.dependent not in (None, "a", "b"):
            raise InputError(f"contact option 'dependent' must be 'a' or 'b', got '{self.dependent}'")


def contact_options(study: StudySpec) -> ContactOptions:
    """Options from ``study.solver.extra`` (keys ``ccx_contact_<field>``); unknown keys are an error."""
    known = {f.name for f in fields(ContactOptions)}
    given: dict[str, Any] = {}
    for key, value in study.solver.extra.items():
        if not key.startswith(EXTRA_PREFIX):
            continue
        name = key[len(EXTRA_PREFIX):]
        if name not in known:
            raise InputError(f"unknown contact option '{key}'", hint=f"known: {', '.join(sorted(EXTRA_PREFIX + n for n in known))}")
        given[name] = value
    return ContactOptions(**given)


@dataclass(frozen=True)
class ContactPlan:
    """What is written for one entry of ``study.contacts``, and why."""

    index: int  # position in study.contacts
    kind: str  # bonded | frictionless | frictional
    method: str  # "tie" | "tied_contact" | "contact_pair" | "shared_nodes" (nothing written)
    dependent: str = ""  # "a" or "b": the side written as the slave surface
    reason: str = ""  # why that side is dependent
    dependent_surface: str = ""
    independent_surface: str = ""
    interaction: str = ""  # name of the *SURFACE INTERACTION, if any
    normal_stiffness: float | None = None  # Pa/m
    stick_slope: float | None = None  # Pa/m
    friction: float = 0.0
    notes: tuple[str, ...] = ()
    tie_tolerance: float | None = None  # m: the POSITION TOLERANCE of a ``*TIE``
    #: Of a ``*TIE``: the nodes of the dependent side, and how far (m) each is from the other side straight across; infinite
    #: for a node that does not lie on it or is more than one element edge away. Those within ``tie_tolerance`` are tied.
    tie_nodes: np.ndarray | None = field(default=None, compare=False, repr=False)
    tie_distance: np.ndarray | None = field(default=None, compare=False, repr=False)
    tie_by_nodes: bool = False  # the card names the nodes within ``tie_tolerance``, not the faces of the dependent side


def _fmt(value: float) -> str:
    x = float(value)
    if not math.isfinite(x):
        raise InputError(f"cannot write the non-finite number {x} into a CalculiX deck", code="bad_value")
    text = repr(x)
    return text if len(text) <= MAX_FIELD_CHARS else f"{x:.13g}"  # 13 digits never exceed 20 characters


def _face_ids(selector: Any, what: str) -> tuple[int, ...]:
    if getattr(selector, "by", None) != "id":
        raise InputError(f"{what} is an unresolved selector ('{getattr(selector, 'by', '?')}')", code="unresolved_selector",
                         hint=_RESOLVE_HINT)
    ids = tuple(sorted({int(i) for i in selector.ids}))
    if not ids:
        raise InputError(f"{what} selects no faces", code="no_faces")
    return ids


def body_materials(study: StudySpec, mesh: Mesh) -> dict[int, Material]:
    """Material of every body from the study's assignments (a later assignment wins, as in ``fea.ccx.model``)."""
    out: dict[int, Material] = {}
    mesh_bodies = [int(b) for b in mesh.body_ids()]
    for assignment in study.materials:
        by = getattr(assignment.bodies, "by", None)
        if by == "all":
            ids = mesh_bodies
        elif by == "id":
            ids = [int(b) for b in assignment.bodies.ids]
        else:
            raise InputError(f"a material assignment selects bodies by '{by}'", code="unresolved_selector",
                             hint="run fea.core.study.resolve_study before writing CalculiX cards")
        material = get_material(assignment.material)
        for body in ids:
            out[body] = material
    return out


def _surface_name(index: int, side: str, faces: tuple[int, ...]) -> str:
    if len(faces) == 1:
        return names.face_surface(faces[0])
    return f"CS{index + 1}{side.upper()}"


def _surface_cards(mesh: Mesh, name: str, side: _Side) -> str:
    """A combined element-face surface for a side with several CAD faces."""
    lines = [f"*SURFACE, NAME={name}, TYPE=ELEMENT\n"]
    lines += [f"{int(mesh.tri_tet[i]) + 1}, S{int(mesh.tri_local[i]) + 1}\n" for i in side.tris]
    return "".join(lines)


def _touching(mesh: Mesh, dep: _Side, ind: _Side) -> int:
    """How many dependent nodes have a node of the independent side within one of its edge lengths."""
    from scipy.spatial import cKDTree

    dist, _ = cKDTree(mesh.nodes[ind.nodes]).query(mesh.nodes[dep.nodes])
    return int(np.count_nonzero(dist <= TOUCH_FACTOR * ind.edge))


def tie_tolerance(study: StudySpec, mesh: Mesh, dep: _Side, ind: _Side, opts: ContactOptions) -> float:
    """The ``POSITION TOLERANCE`` of a ``*TIE`` in m: the distance within which the in-house tie of the same study ties a node.

    Its round-off is in it, as in ``fea.fem.ties``: without it a gap of exactly the tolerance would be tied there and not
    by CalculiX, which compares with coordinates it reads from text.
    """
    if opts.tie_position_tolerance is not None:
        tolerance = opts.tie_position_tolerance
    else:
        tolerance = _tolerance(dep, TieOptions(position_tolerance=study.solver.extra.get(INHOUSE_TOLERANCE_KEY), prefix=NONLINEAR_PREFIX))
    largest = max(float(np.abs(mesh.nodes[side.nodes]).max(initial=0.0)) for side in (dep, ind))
    return float(tolerance * (1.0 + TOLERANCE_SLACK) + ROUND_OFF_FACTOR * np.finfo(np.float64).eps * largest)


def _reached(mesh: Mesh, label: str, dependent: str, other: str, dep: _Side, ind: _Side, tolerance: float) -> tuple[np.ndarray, np.ndarray]:
    """The dependent nodes of a tie and their distances from the other side. A joint without a node to tie is refused here:
    CalculiX would only warn and solve two loose bodies."""
    from fea.ccx._reactions import side_distance

    nodes, distance = side_distance(mesh, dep.faces, ind.faces, max(TOUCH_FACTOR * ind.edge, tolerance))
    if (distance <= tolerance).any():
        return nodes, distance
    nearest = float(distance.min())
    if math.isfinite(nearest):
        found = f"the nearest is {nearest:.3g} m away"
        hint = (f"bonded faces must lie on each other: check the face selection, or set solver.extra['{EXTRA_PREFIX}tie_position_tolerance'] (in m) "
                "above the gap if the gap is meant")
    else:
        found = "none lies straight across from it within one element edge"
        hint = ("bonded faces must lie on each other: check the face selection; or let the other side follow, with "
                f"solver.extra['{EXTRA_PREFIX}dependent'] = '{other}'")
    raise InputError(
        f"{label}: no node of side {dependent} lies within {tolerance:.3g} m of side {other}, so nothing would be tied: {found}", code="contact_gap",
        hint=hint, details={"tolerance": tolerance, "nearest": nearest if math.isfinite(nearest) else None})


def _some_beside(mesh: Mesh, dep: _Side, ind: _Side, left: np.ndarray, tolerance: float) -> bool:
    """Whether a node of ``left``, which is not to be tied, lies so near the other side that CalculiX could tie it."""
    from fea.ccx._reactions import tie_points

    return bool(left.size and np.isin(left, tie_points(mesh, [(dep.faces, ind.faces)], tolerance).node).any())


def _softer_modulus(materials: Mapping[int, Material], a: _Side, b: _Side) -> float:
    moduli = []
    for body in (*a.bodies, *b.bodies):
        if body not in materials:
            raise InputError(f"body {body} has no material", code="missing_material",
                             hint="contact stiffness defaults need the Young's modulus of both bodies")
        moduli.append(float(materials[body].youngs_modulus))
    return min(moduli)


def plan_contacts(
    study: StudySpec, mesh: Mesh, materials: Mapping[int, Material] | None = None, options: ContactOptions | None = None,
) -> list[ContactPlan]:
    """Decide, for every contact of the study, what is written: method, dependent side, stiffnesses."""
    opts = options or contact_options(study)
    plans: list[ContactPlan] = []
    if not study.contacts:
        return plans
    mats = dict(materials) if materials is not None else body_materials(study, mesh)
    constrained = supported_nodes(study, mesh, hint=_RESOLVE_HINT)
    for index, contact in enumerate(study.contacts):
        plans.append(_plan_one(index, contact, study, mesh, mats, constrained, opts))
    return plans


def _plan_one(index: int, contact: Contact, study: StudySpec, mesh: Mesh, mats: Mapping[int, Material], constrained: np.ndarray,
              opts: ContactOptions) -> ContactPlan:
    label = f"contact {index + 1} ({contact.kind})"
    faces_a = _face_ids(contact.faces_a, f"{label}: faces_a")
    faces_b = _face_ids(contact.faces_b, f"{label}: faces_b")
    both = sorted(set(faces_a) & set(faces_b))
    if both:
        raise InputError(f"{label}: face(s) {both} are on both sides", code="contact_same_face")
    a, b = _side(mesh, faces_a), _side(mesh, faces_b)
    if set(a.bodies) & set(b.bodies):
        raise InputError(
            f"{label}: both sides belong to body(ies) {sorted(set(a.bodies) & set(b.bodies))}", code="contact_same_body",
            hint="a contact joins faces of two different bodies; self-contact is not supported",
        )

    shared = np.intersect1d(a.nodes, b.nodes, assume_unique=True)
    if shared.size:
        whole = shared.size == min(a.nodes.size, b.nodes.size)
        if contact.kind == "bonded" and whole:
            note = f"faces {list(faces_a)} and {list(faces_b)} share their {shared.size} nodes: already bonded, nothing written"
            log.info("%s: %s", label, note)
            return ContactPlan(index, contact.kind, "shared_nodes", notes=(note,))
        raise InputError(
            f"{label}: the two sides share {shared.size} mesh nodes (a conformal interface)", code="conformal_interface",
            hint="contact needs separate nodes on the two bodies: mesh with conformal_interfaces=false"
            + ("" if contact.kind != "bonded" else "; a fully shared interface needs no bonded contact at all"),
            details={"shared_nodes": int(shared.size), "faces_a": list(faces_a), "faces_b": list(faces_b)},
        )

    tie = contact.kind == "bonded" and opts.bonded_method == "tie"
    if opts.dependent is not None:
        dependent, reason = opts.dependent, "set by the 'dependent' option"
    else:
        dependent, reason = choose_dependent(a, b, constrained, tie=tie)
    dep, ind = (a, b) if dependent == "a" else (b, a)
    other = "b" if dependent == "a" else "a"
    notes: list[str] = []

    if contact.kind == "bonded":
        near = _touching(mesh, dep, ind)
        if near == 0:
            raise InputError(
                f"{label}: faces {list(faces_a)} and {list(faces_b)} do not touch", code="contact_gap",
                hint="bonded faces must lie on each other; check the face selection",
            )
        if near < dep.nodes.size:
            notes.append(f"{dep.nodes.size - near} of {dep.nodes.size} dependent nodes are farther than one element "
                         "edge from the other side and may stay unconnected")
        if tie and constrained.size and np.isin(dep.nodes, constrained, assume_unique=True).any():
            notes.append("dependent nodes also carry supports; CalculiX leaves the supported degrees of freedom "
                         "of those nodes out of the tie")

    plan = {
        "index": index, "kind": contact.kind, "dependent": dependent, "reason": reason,
        "dependent_surface": _surface_name(index, dependent, dep.faces),
        "independent_surface": _surface_name(index, other, ind.faces),
    }
    if tie:
        tolerance = tie_tolerance(study, mesh, dep, ind, opts)
        nodes, distance = _reached(mesh, label, dependent, other, dep, ind, tolerance)
        return ContactPlan(method="tie", notes=tuple(notes), tie_tolerance=tolerance, tie_nodes=nodes, tie_distance=distance,
                           tie_by_nodes=_some_beside(mesh, dep, ind, nodes[distance > tolerance], tolerance), **plan)

    stiffness = opts.normal_stiffness
    if stiffness is None:
        length = opts.reference_length if opts.reference_length is not None else dep.edge
        stiffness = opts.stiffness_factor * _softer_modulus(mats, a, b) / length
    stick = opts.stick_slope if opts.stick_slope is not None else opts.stick_slope_ratio * stiffness
    interaction = f"CI{index + 1}"
    if contact.kind == "bonded":
        return ContactPlan(method="tied_contact", interaction=interaction, normal_stiffness=stiffness, stick_slope=stick,
                           notes=tuple(notes), **plan)
    if contact.kind == "frictional":
        if not contact.friction > 0.0:
            raise InputError(f"{label}: frictional contact needs a friction coefficient above zero", code="no_friction",
                             hint="set 'friction', or use kind 'frictionless'")
        return ContactPlan(method="contact_pair", interaction=interaction, normal_stiffness=stiffness, stick_slope=stick,
                           friction=float(contact.friction), notes=tuple(notes), **plan)
    if contact.friction > 0.0:
        notes.append(f"friction {contact.friction:g} is ignored: the contact is frictionless")
    return ContactPlan(method="contact_pair", interaction=interaction, normal_stiffness=stiffness, notes=tuple(notes), **plan)


def contact_pairs(plans: list[ContactPlan]) -> list[ContactPlan]:
    """The contacts CalculiX reports contact results for: those written as a contact pair (a ``*TIE`` has none)."""
    return [p for p in plans if p.method in ("contact_pair", "tied_contact")]


def pair_set_name(plan: ContactPlan) -> str:
    """How ``fea.ccx.dat`` names the force totals of a pair: "<dependent surface>/<independent surface>"."""
    return f"{plan.dependent_surface}/{plan.independent_surface}"


def dependent_nodes(study: StudySpec, mesh: Mesh, plans: list[ContactPlan]) -> np.ndarray:
    """Boolean mask of the nodes on the dependent sides of the contact pairs: CalculiX has contact results only there."""
    mask = np.zeros(mesh.n_nodes, dtype=bool)
    for plan in contact_pairs(plans):
        contact = study.contacts[plan.index]
        mask[mesh.face_nodes(list(_face_ids(contact.faces_a if plan.dependent == "a" else contact.faces_b, "contact faces")))] = True
    return mask


def _comment(text: str) -> str:
    return f"** {text}"[:MAX_LINE_CHARS] + "\n"


def _refusals(kind: str, allow_mortar: bool, dynamic: bool, methods: list[str]) -> list[Refusal]:
    """The refusals of a deck whose contacts are written by ``methods`` (``ContactPlan.method``), in the order they are raised."""
    out: list[Refusal] = []
    if not any(method in ("contact_pair", "tied_contact") for method in methods):
        return out  # no contact pair is written, so no formulation is used
    if kind == "mortar" and not allow_mortar:
        out.append(Refusal(
            "mortar contact is not offered: it crashed both CalculiX 2.24 builds on the two-block test of this platform",
            code="ccx_mortar_contact",
            hint=f"set solver.extra['ccx_contact_type'] to '{WORKING_TYPES[0]}' (face-to-face penalty contact, the default and the tested "
                 f"formulation) or to '{WORKING_TYPES[1]}'. To try mortar on a newer CalculiX build, set solver.extra['{MORTAR_OVERRIDE}'] to true"))
    if kind == "mortar" and dynamic:
        out.append(Refusal("mortar contact is available in static steps only (CalculiX manual 6.7.8)", code="ccx_mortar_in_dynamics",
                           hint="use the default face-to-face penalty contact"))
    if "tied_contact" in methods and kind != "surface_to_surface":
        out.append(Refusal("tied contact needs face-to-face penalty contact for every pair of the deck", code="ccx_tied_contact_type",
                           hint="keep ccx_contact_type at 'surface_to_surface', or bond with bonded_method='tie'"))
    return out


def refused(study: StudySpec, mesh: Mesh | None = None, materials: Mapping[int, Material] | None = None,
            options: ContactOptions | None = None) -> list[Refusal]:
    """What ``contact_cards`` refuses for this study, in the order it raises it; empty when it writes the contacts. Nothing is written.

    With the mesh the answer is the writer's own. Without it only what is certain is listed: nothing is written for a
    bonded contact whose faces share their nodes, so a bonded contact counts as no contact pair, and one that is to be
    written as ``tied_contact`` in a deck that cannot have it is refused in the run (``ccx_tied_contact_type``). A wrong
    option or a wrong contact is no refusal: the writer raises its own ``InputError`` for it.
    """
    if not study.contacts:
        return []

    def option(name: str) -> Any:
        if options is not None:
            return getattr(options, name)
        return study.solver.extra.get(EXTRA_PREFIX + name, ContactOptions.__dataclass_fields__[name].default)

    if mesh is not None:
        try:
            methods = [plan.method for plan in plan_contacts(study, mesh, materials, options)]
        except FeaError:  # a wrong contact or option: the writer says so itself
            return []
    else:
        methods = ["tie" if contact.kind == "bonded" else "contact_pair" for contact in study.contacts]
    return _refusals(option("type"), option("allow_mortar") is True, study.type == StudyType.DYNAMIC, methods)


def contact_cards(
    study: StudySpec,
    mesh: Mesh,
    materials: Mapping[int, Material] | None = None,
    options: ContactOptions | None = None,
    *,
    output_parameters: str = "",
) -> tuple[str, str]:
    """Cards for ``study.contacts``: ``(model_cards, step_cards)``.

    ``model_cards`` (surfaces, ``*TIE``, ``*SURFACE INTERACTION``, ``*CONTACT PAIR``) must be placed before
    the first ``*STEP``. ``step_cards`` (contact output and contact controls) go inside each step;
    ``output_parameters`` is appended to the output keyword lines, e.g. ``", TIME POINTS=TPOUT"``.
    """
    opts = options or contact_options(study)
    plans = plan_contacts(study, mesh, materials, opts)
    model: list[str] = []
    step: list[str] = []
    written: set[str] = set()
    pairs = contact_pairs(plans)
    raise_first(_refusals(opts.type, opts.allow_mortar, study.type == StudyType.DYNAMIC, [p.method for p in plans]))
    if opts.type == "mortar" and pairs:  # asked for by name, with the override
        log.warning("mortar contact was let through by %s: it crashed both CalculiX 2.24 builds on the two-block test of this "
                    "platform; face-to-face penalty contact is the tested formulation", MORTAR_OVERRIDE)

    for plan in plans:
        contact = study.contacts[plan.index]
        if plan.method == "shared_nodes":
            model.append(_comment(f"contact {plan.index + 1}: {plan.notes[0]}"))
            continue
        model.append(_comment(f"contact {plan.index + 1}: {plan.kind}, {plan.method}; dependent side {plan.dependent} "
                              f"({plan.reason})"))
        for side_name, selector in (("a", contact.faces_a), ("b", contact.faces_b)):
            faces = _face_ids(selector, "contact faces")
            name = _surface_name(plan.index, side_name, faces)
            if len(faces) > 1 and name not in written:
                model.append(_surface_cards(mesh, name, _side(mesh, faces)))
                written.add(name)
        if plan.method == "tie":
            tied = plan.dependent_surface
            if plan.tie_by_nodes:
                tied = f"TN{plan.index + 1}"
                rows = "".join(f"{node + 1}\n" for node in plan.tie_nodes[plan.tie_distance <= plan.tie_tolerance].tolist())
                model.append(f"*SURFACE, NAME={tied}, TYPE=NODE\n{rows}")
            model.append(f"*TIE, NAME=TIE{plan.index + 1}, POSITION TOLERANCE={_fmt(plan.tie_tolerance)}, ADJUST=NO\n"
                         f"{tied}, {plan.independent_surface}\n")
            continue
        model.append(f"*SURFACE INTERACTION, NAME={plan.interaction}\n")
        if plan.method == "tied_contact":
            model.append(f"*SURFACE BEHAVIOR, PRESSURE-OVERCLOSURE=TIED\n{_fmt(plan.normal_stiffness)}\n")
            # the friction coefficient is irrelevant for tied behaviour; the stick slope is what counts
            model.append(f"*FRICTION\n1., {_fmt(plan.stick_slope)}\n")
            kind = _TYPE_TEXT["surface_to_surface"]
        else:
            model.append(f"*SURFACE BEHAVIOR, PRESSURE-OVERCLOSURE=LINEAR\n{_fmt(plan.normal_stiffness)}\n")
            if plan.friction > 0.0:
                model.append(f"*FRICTION\n{_fmt(plan.friction)}, {_fmt(plan.stick_slope)}\n")
            kind = _TYPE_TEXT[opts.type]
        adjust = f", ADJUST={_fmt(opts.adjust)}" if opts.adjust is not None else ""
        model.append(f"*CONTACT PAIR, INTERACTION={plan.interaction}, TYPE={kind}{adjust}\n"
                     f"{plan.dependent_surface}, {plan.independent_surface}\n")

    if pairs:
        if opts.output:
            step.append(f"*CONTACT FILE{output_parameters}\nCDIS, CSTR\n")
            if opts.type == "surface_to_surface":
                step += [f"*CONTACT PRINT{output_parameters}, SLAVE={p.dependent_surface}, MASTER={p.independent_surface}\nCF\n"
                         for p in pairs]
        controls = (opts.delcon, opts.alea, opts.kscalemax, opts.max_iterations)
        if any(v is not None for v in controls):
            values = [d if v is None else v for v, d in zip(controls, CONTROLS_CONTACT_DEFAULTS, strict=True)]
            step.append(f"*CONTROLS, PARAMETERS=CONTACT\n{_fmt(values[0])}, {_fmt(values[1])}, {int(values[2])}, {int(values[3])}\n")
    return "".join(model), "".join(step)
