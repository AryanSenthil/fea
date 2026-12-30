"""The contact side of the explicit study adapter: its options, the engine's contact set-up, checks and summary.

Contact pairs come from ``study.contacts`` (``frictionless`` and ``frictional``; ``bonded`` pairs must share
their nodes), rigid walls from ``study.rigid_walls`` and contact of everything with everything from
``study.general_contact``. What those fields cannot say, and the older form of the last two, is read from
``study.solver.extra`` (a field and its older key together are refused):

``explicit_rigid_walls``
    A list of rigid planes, each ``{"point": [x, y, z], "normal": [nx, ny, nz]}`` with the optional keys
    ``"friction"`` (Coulomb coefficient, default 0), ``"velocity"`` (``[vx, vy, vz]`` in m/s, constant, default at
    rest), ``"faces"`` (CAD face ids whose nodes can touch the wall; default every surface node), ``"name"`` and
    ``"penalty"``. The normal points to the side the bodies are on; it need not have unit length.
``explicit_general_contact``
    ``true``, or ``{"friction": mu, "bodies": [ids]}``: every outer face (of those bodies) against every other
    and against itself. With contact pairs in ``study.contacts`` beside it, general contact keeps every outer face, those
    of the pairs too, and leaves to each pair only what that pair holds (``pairs_beside``).
``explicit_contact_penalty``, ``explicit_contact_friction_stiffness``, ``explicit_contact_max_penetration``,
``explicit_contact_initial_penetration`` (``"refuse"``, ``"offset"`` or ``"allow"``),
``explicit_contact_initial_penetration_tolerance``, ``explicit_contact_search_margin``,
``explicit_contact_search_speed_factor``, ``explicit_contact_max_candidates``, ``explicit_contact_frequency_floor``, ``explicit_contact_scheme``
    The fields of ``fea.explicit.contact.ContactOptions`` with the same names. Not set: that module's defaults.
"""

from __future__ import annotations

import math
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from fea.core.errors import InputError
from fea.core.mesh import Mesh
from fea.core.results import Check
from fea.core.study import StudySpec, added_inputs
from fea.explicit.contact_surface import part_labels
from fea.explicit.extras import EXTRA_OPTIONS, default_of
from fea.explicit.options import ContactSetup, ExplicitResult

WALLS_KEY = "explicit_rigid_walls"
GENERAL_KEY = "explicit_general_contact"
CONTACT_PREFIX = "explicit_contact_"
PENALTY_KEY = CONTACT_PREFIX + "penalty"
GENERAL_NAME = "general contact"
INITIAL_PENETRATION_CHOICES = ("refuse", "offset", "allow")
#: Where the contact module looks for contact: at the surface nodes, or at points inside the surface triangles.
SCHEME_CHOICES = ("nodes", "points")

#: The contact keys of ``study.solver.extra``. None: not given, so the contact module takes its own default (``fea.explicit.extras``).
CONTACT_DEFAULTS: dict[str, Any] = {
    name: None for name in EXTRA_OPTIONS if name in (WALLS_KEY, GENERAL_KEY) or name.startswith(CONTACT_PREFIX)}
_POSITIVE = ("penalty", "friction_stiffness", "max_penetration", "search_margin")
_NOT_NEGATIVE = ("initial_penetration_tolerance", "search_speed_factor", "frequency_floor")
_WALL_KEYS = ("point", "normal", "friction", "velocity", "faces", "name", "penalty")

#: Energy and contact records over the event when contact is on and the owner names no interval: impacts are short.
CONTACT_ENERGY_RECORDS = 1000
#: The penetration check passes up to this share of the smallest element size.
PENETRATION_PASS = 0.1
#: The contact energy check passes while the energy contact created or lost stays below this share of the largest energy.
CONTACT_ENERGY_PASS = 0.01
#: The contact step check passes while contact leaves at least this share of the stable step the elements allow.
CONTACT_STEP_PASS = 0.8
#: A start overlap of curved faces up to this share of the element size is put down to the facets of two meshes.
FACET_OVERLAP = 0.05
#: Check names.
CHECK_MADE = "contact_made"
CHECK_STEP = "contact_time_step"
CHECK_PENETRATION = "contact_penetration"
CHECK_CONTACT_ENERGY = "contact_energy"
CHECK_RELEASED = "contact_released"
CHECK_POINT_FRICTION = "contact_points_friction"
CHECK_FLUSH = "contact_flush_edges"
CHECK_CROSSED = "contact_edges_crossed"
CHECK_FORCE_STEADY = "contact_force_steady"
#: Record intervals that the averaged force of a wall or pair spans, and the moving mean of the check ``contact_force_steady``.
FORCE_WINDOW_RECORDS = 4
#: That check passes while three quarters of the records (``FORCE_SWING_QUANTILE``, in percent) lie within this share of the
#: largest averaged force of their moving mean.
FORCE_SWING_PASS = 0.1
FORCE_SWING_QUANTILE = 75.0
#: Records whose moving mean is below this share of the largest carry next to nothing and are left out of that check, and
#: with fewer than ``FORCE_SWING_MIN_RECORDS`` records left the contact was too short for its records to say anything.
FORCE_SWING_FLOOR = 0.05
FORCE_SWING_MIN_RECORDS = 20
#: Damping ratio of the slowest motion of the part that the ``transient.rayleigh_alpha`` named for a quasi-static event gives.
QUASI_STATIC_DAMPING_RATIO = 0.5
#: From this friction coefficient on the result says that an undamped body can shake itself while it slides.
CHATTER_FRICTION = 0.3
#: Units of ``summary["contact_history"]``.
CONTACT_UNITS = {"time": "s", "max_penetration": "m", "active": "1", "released": "1", "wall_force": "N", "pair_force": "N",
                 "wall_impulse": "N s", "pair_impulse": "N s"}

ProblemTuple = tuple[str, str, str, bool]  # code, reason, hint, whether the study is wrong on any engine


# ------------------------------------------------------------------------------------------ option values
def _number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def _vector(value: Any) -> tuple[float, float, float] | None:
    if isinstance(value, (list, tuple)) and len(value) == 3 and all(_number(x) for x in value):
        return (float(value[0]), float(value[1]), float(value[2]))
    return None


def _ids(value: Any) -> list[int] | None:
    ok = isinstance(value, (list, tuple)) and len(value) > 0 and all(isinstance(x, int) and not isinstance(x, bool) for x in value)
    return [int(x) for x in value] if ok else None


def _wall(index: int, item: Any) -> dict[str, Any] | None:
    """One rigid wall in the checked form, or None when it is unusable."""
    if not isinstance(item, Mapping) or set(item) - set(_WALL_KEYS):
        return None
    point, normal = _vector(item.get("point")), _vector(item.get("normal"))
    velocity = _vector(item.get("velocity", [0.0, 0.0, 0.0]))
    friction, penalty, faces, name = item.get("friction", 0.0), item.get("penalty"), item.get("faces"), item.get("name", f"wall {index}")
    length = math.sqrt(sum(x * x for x in normal)) if normal else 0.0
    if point is None or velocity is None or not length > 0.0 or not (_number(friction) and friction >= 0.0) or not isinstance(name, str):
        return None
    if not (penalty is None or (_number(penalty) and penalty > 0.0)) or not (faces is None or _ids(faces)):
        return None
    return {"point": point, "normal": tuple(x / length for x in normal), "velocity": velocity, "friction": float(friction),
            "penalty": None if penalty is None else float(penalty), "faces": None if faces is None else _ids(faces), "name": name}


def check_contact_option(name: str, value: Any) -> tuple[Any, str]:
    """The value of one contact option in the form the adapter uses, or the reason it is unusable: (value, problem)."""
    if name == WALLS_KEY:
        items = [value] if isinstance(value, Mapping) else [] if value is None else value
        walls = [_wall(i, item) for i, item in enumerate(items)] if isinstance(items, (list, tuple)) else [None]
        problem = ('must be a list of {"point": [x, y, z], "normal": [nx, ny, nz]} with the optional keys "friction" (0 or more), '
                   '"velocity" [vx, vy, vz], "faces" [ids], "name" and "penalty" (positive); the normal cannot be zero')
        return ([], problem) if any(w is None for w in walls) else (walls, "")
    if name == GENERAL_KEY:
        if value is None or value is False:
            return None, ""
        asked = {} if value is True else value
        problem = 'must be true, or {"friction": mu, "bodies": [ids]} with a friction of 0 or more'
        if not isinstance(asked, Mapping) or set(asked) - {"friction", "bodies"}:
            return None, problem
        friction, bodies = asked.get("friction", 0.0), asked.get("bodies")
        if not (_number(friction) and friction >= 0.0) or not (bodies is None or _ids(bodies)):
            return None, problem
        return {"friction": float(friction), "bodies": None if bodies is None else _ids(bodies)}, ""
    if value is None:
        return None, ""
    key = name[len(CONTACT_PREFIX):]
    if key in ("initial_penetration", "scheme"):
        choices = INITIAL_PENETRATION_CHOICES if key == "initial_penetration" else SCHEME_CHOICES
        ok = isinstance(value, str) and value in choices
        return (value if ok else None), "" if ok else f"must be one of {', '.join(choices)}"
    if key == "max_candidates":
        ok = _number(value) and int(value) == value and value >= 1
        return (int(value) if ok else None), "" if ok else "must be a whole number of at least 1"
    if key in _NOT_NEGATIVE:
        ok = _number(value) and value >= 0.0
        return (float(value) if ok else None), "" if ok else "must be a number of zero or more"
    ok = _number(value) and value > 0.0
    return (float(value) if ok else None), "" if ok else "must be a positive number"


# ------------------------------------------------------------------------------------------ what is asked for
def given_as(study: StudySpec, field: str, key: str) -> str:
    """Where the study gives an input: its own field, or the older ``solver.extra`` key."""
    return field if field and field in added_inputs(study) else f"solver.extra['{key}']"


def sliding_pairs(study: StudySpec) -> list[tuple[int, Any]]:
    """(index, contact) of every contact of the study that can slide and separate."""
    return [(index, contact) for index, contact in enumerate(study.contacts) if contact.kind != "bonded"]


def has_contact(study: StudySpec, options: Mapping[str, Any]) -> bool:
    """Whether the run needs the contact module."""
    return bool(sliding_pairs(study) or options.get(WALLS_KEY) or options.get(GENERAL_KEY) is not None)


def pair_names(study: StudySpec, options: Mapping[str, Any]) -> list[str]:
    """A name for each surface pair, in the order the engine gets them."""
    names = [f"contacts[{index}] ({contact.kind})" for index, contact in sliding_pairs(study)]
    return names + ([GENERAL_NAME] if options.get(GENERAL_KEY) is not None else [])


def pairs_beside(study: StudySpec) -> tuple[tuple[tuple[int, ...], tuple[int, ...]], ...]:
    """The two face sets of each contact pair of the study that can slide and separate, in the order of ``sliding_pairs``:
    the pairs general contact stands beside (``SurfacePair.beside``).

    General contact keeps every outer face, those of the pairs too: a part outside a pair that meets a face of the pair is
    held like on any other face. What it leaves to a pair is what that pair holds: the nodes of the pair's faces on one
    side are not tested against the part the other side lies on. The pair holds them there with its own friction, and held
    twice they would be pushed twice."""
    return tuple((tuple(int(face) for face in contact.faces_a.ids), tuple(int(face) for face in contact.faces_b.ids))
                 for _, contact in sliding_pairs(study))


def general_surface(mesh: Mesh, general: Mapping[str, Any]) -> list[int]:
    """The CAD faces general contact acts on: every outer face of its bodies."""
    from fea.explicit.contact_surface import exterior_faces

    return exterior_faces(mesh, general["bodies"])


def study_notes(study: StudySpec) -> list[str]:
    """What the adapter does with the study's contacts that the owner may not expect."""
    return [f"contacts[{index}] is frictionless: its friction coefficient {contact.friction:g} is not used"
            for index, contact in sliding_pairs(study) if contact.kind == "frictionless" and contact.friction > 0.0]


def wall_nodes(mesh: Mesh, wall: Mapping[str, Any]) -> np.ndarray:
    """Nodes that can touch a wall: those of its faces, or every surface node."""
    return np.unique(mesh.tris) if wall["faces"] is None else mesh.face_nodes(list(wall["faces"]))


def wall_gaps(points: np.ndarray, wall: Mapping[str, Any], time: float = 0.0) -> np.ndarray:
    """Distance [m] of points in front of a wall at ``time`` (negative: behind it)."""
    at = np.asarray(wall["point"]) + time * np.asarray(wall["velocity"])
    return (np.asarray(points) - at) @ np.asarray(wall["normal"])


def _triple(values: Any) -> str:
    return "(" + ", ".join(f"{float(x):.4g}" for x in values) + ")"


def _walls_facing_away(study: StudySpec, mesh: Mesh, options: Mapping[str, Any], part_of: np.ndarray) -> list[ProblemTuple]:
    """Walls that have a whole part behind them: the normal points away from it."""
    out: list[ProblemTuple] = []
    if options.get(CONTACT_PREFIX + "initial_penetration") in ("offset", "allow"):  # the owner accepts such a start
        return out
    for wall in options.get(WALLS_KEY) or []:
        nodes = wall_nodes(mesh, wall)
        gaps = wall_gaps(mesh.nodes[nodes], wall)
        parts = np.unique(part_of[nodes])
        behind = [int(p) for p in parts if p >= 0 and gaps[part_of[nodes] == p].max() < 0.0]
        if behind:
            bodies = sorted({int(b) for b in mesh.tet_body[np.isin(part_of[mesh.tets[:, 0]], behind)]})
            who = "the model lies" if len(behind) == parts.size else f"body id(s) {bodies} lie"
            out.append(("wall_facing_away",
                        f"{who} entirely behind rigid wall '{wall['name']}': its normal {_triple(wall['normal'])} must point to the side "
                        "the parts are on, away from the wall's own material",
                        f"turn the normal round, to {_triple([-x + 0.0 for x in wall['normal']])}"
                        + ("" if len(behind) == parts.size else ", or give the wall the 'faces' that are to touch it"
                           + (f" (only a wall in solver.extra['{WALLS_KEY}'] takes them)" if study.rigid_walls else "")
                           + ": the plane is infinite and acts on every surface node otherwise"), True))
    return out


def mesh_problems(study: StudySpec, mesh: Mesh, options: Mapping[str, Any], node_part: np.ndarray) -> list[ProblemTuple]:
    """Bonded pairs must share their nodes (there is no tie between separate meshes); sliding pairs must not; no wall may
    face away from the parts (``node_part``: the part of every node, from ``part_labels``); and the bodies general contact
    is limited to must be bodies of the mesh with an outer face."""
    out = _walls_facing_away(study, mesh, options, node_part)
    general = options.get(GENERAL_KEY)
    if general is not None and general["bodies"] is not None:
        where, has = given_as(study, "general_contact", GENERAL_KEY), sorted(int(body) for body in mesh.body_ids())
        missing = sorted(set(general["bodies"]) - set(has))
        if missing:
            out.append(("general_contact_no_such_body", f"{where} names body id(s) {missing}, which the mesh does not have: its bodies are {has}",
                        "name bodies of the mesh, or leave 'bodies' out for general contact between all of them", True))
        elif not general_surface(mesh, general):
            out.append(("general_contact_no_faces", f"bodies {general['bodies']} of {where} have no outer face: they lie inside other bodies and "
                        "share every face with them, so general contact has no face to act on",
                        "name bodies with an outer face, or leave general contact out", True))
    for index, contact in enumerate(study.contacts):
        a = mesh.face_nodes(list(contact.faces_a.ids))
        b = mesh.face_nodes(list(contact.faces_b.ids))
        common, smaller = int(np.intersect1d(a, b).size), int(min(a.size, b.size))
        if contact.kind != "bonded":
            if common:
                out.append(("contact_on_shared_nodes", f"contact {index} is {contact.kind}, and its two sides share {common} of "
                            f"{smaller} nodes: they are one mesh there and cannot slide or separate",
                            "mesh the bodies with conformal_interfaces off so that each side has its own nodes", True))
        elif common < smaller:
            out.append(("contact_not_supported", f"bonded contact {index} joins faces that do not share their nodes ({common} of "
                        f"{smaller} are common): the explicit engine has no tie between separate meshes",
                        "mesh the bodies conformally (shared nodes), or use backend 'ccx' for a tied contact", False))
    return out


def parts_in_contact(mesh: Mesh, study: StudySpec, options: Mapping[str, Any], parts: Sequence[Sequence[int]],
                     node_part: np.ndarray) -> set[tuple[int, int]]:
    """Pairs of parts (index into ``parts``, the smaller one first) that a contact pair or general contact keeps apart.
    General contact keeps every outer face of its bodies, also beside contact pairs, so it holds every two of its parts."""
    covered: set[tuple[int, int]] = set()
    general = options.get(GENERAL_KEY)
    inside = [True] * len(parts)
    if general is not None and general["bodies"] is not None:
        inside = [bool(set(part) & set(general["bodies"])) for part in parts]
    for _, contact in sliding_pairs(study):
        side_a = np.unique(node_part[mesh.face_nodes(list(contact.faces_a.ids))])
        side_b = np.unique(node_part[mesh.face_nodes(list(contact.faces_b.ids))])
        covered.update((min(int(i), int(j)), max(int(i), int(j))) for i in side_a for j in side_b if i != j)
    if general is not None:
        covered.update((i, j) for i in range(len(parts)) for j in range(i + 1, len(parts)) if inside[i] and inside[j])
    return covered


def parts_without_contact(mesh: Mesh, study: StudySpec, options: Mapping[str, Any], parts: Sequence[Sequence[int]],
                          node_part: np.ndarray) -> list[list[list[int]]]:
    """Pairs of parts (as lists of body ids) that no contact pair and no general contact keeps apart."""
    covered = parts_in_contact(mesh, study, options, parts, node_part)
    return [[list(parts[i]), list(parts[j])] for i in range(len(parts)) for j in range(i + 1, len(parts)) if (i, j) not in covered]


# ------------------------------------------------------------------------------------------ the engine input
def contact_setup(mesh: Mesh, study: StudySpec, options: Mapping[str, Any]) -> ContactSetup | None:
    """The contact of a planned study for ``run_explicit``; None when the study has none."""
    if not has_contact(study, options):
        return None
    from fea.explicit.contact import ContactOptions, RigidWall, SurfacePair

    pairs = [SurfacePair(faces_a=tuple(contact.faces_a.ids), faces_b=tuple(contact.faces_b.ids),
                         friction=float(contact.friction) if contact.kind == "frictional" else 0.0)
             for _, contact in sliding_pairs(study)]
    general = options.get(GENERAL_KEY)
    if general is not None:
        pairs.append(SurfacePair(faces_a=tuple(general_surface(mesh, general)), friction=general["friction"], beside=pairs_beside(study)))
    walls = [RigidWall(point=w["point"], normal=w["normal"], velocity=w["velocity"], friction=w["friction"], penalty=w["penalty"],
                       faces=None if w["faces"] is None else tuple(w["faces"]), name=w["name"])
             for w in options.get(WALLS_KEY) or []]
    given = {key[len(CONTACT_PREFIX):]: value for key, value in options.items() if key.startswith(CONTACT_PREFIX) and value is not None}
    return ContactSetup(pairs=tuple(pairs), walls=tuple(walls), options=ContactOptions(**given) if given else None)


def _places(scheme: str | None) -> str:
    """What the contact counts: surface nodes, or the points inside the surface triangles."""
    return "contact point(s)" if scheme == "points" else "node(s)"


def explain_start_penetration(exc: InputError, mesh: Mesh, study: StudySpec, options: Mapping[str, Any]) -> InputError:
    """The contact module's refusal of an overlapping start in the words of the study: which contact, where, how deep, what to do."""
    worst = list(exc.details.get("worst", []))
    if not worst:
        return exc
    first, count = worst[0], int(exc.details.get("count", len(worst)))
    depth, size = float(first["depth"]), element_size(mesh)
    walls, names = options.get(WALLS_KEY) or [], pair_names(study, options)
    key = f"solver.extra['{CONTACT_PREFIX}initial_penetration']"
    if first.get("wall") is not None and int(first["wall"]) < len(walls):
        wall = walls[int(first["wall"])]
        against = f"rigid wall '{wall['name']}'"
        move = f"move the part along {_triple(wall['normal'])} by {depth:.4g} m or more, or move the wall back by that much"
    else:
        pair = first.get("pair")
        name = names[int(pair)] if pair is not None and int(pair) < len(names) else str(first.get("against", "a surface"))
        against = f"CAD face {first['face']} in {name}" if first.get("face") is not None else name
        move = f"move the parts apart by {depth:.4g} m or more"
        if depth <= FACET_OVERLAP * size:
            move += (" (an overlap this small is often two curved faces that touch in the CAD model and were meshed apart: their flat "
                     "facets cut into each other)")
    return InputError(
        f"the parts overlap at the start: {count} {_places(options.get(f'{CONTACT_PREFIX}scheme'))} lie inside another surface or behind a wall, the deepest by {depth:.4g} m "
        f"({100.0 * depth / size:.2g} % of the smallest element) at {_triple(first['position'])} m, into {against}. Penalty contact "
        "would throw them apart in the first step",
        code=exc.code, details=exc.details,
        hint=f"{move}; or set {key} to 'offset' to take this start as touching without force ('allow' starts with the force)")


#: How the engine's own names for the contact options read in a study.
_OPTION_WORDS = ("search_margin", "max_candidates", "max_penetration")


def explain_missed(hint: str) -> str:
    """The engine's advice on a missed contact with the option names a study uses."""
    for word in _OPTION_WORDS:
        hint = hint.replace(word, f"{CONTACT_PREFIX}{word}")
    hint = hint.replace("dt_safety", "explicit_dt_safety").replace("max_chunk_steps", "explicit_max_chunk_steps")
    return f"{hint} (all in solver.extra)"


def explain_divergence(hint: str, options: Mapping[str, Any]) -> str:
    """The engine's advice on a run that blew up, with the option names a study uses; a contact penalty above its default comes first."""
    default = default_of(PENALTY_KEY)
    given = options.get(PENALTY_KEY)
    raised = [f"solver.extra['{PENALTY_KEY}'] is {given:g}"] if given is not None and given > default else []
    raised += [f"the penalty of rigid wall '{wall['name']}' is {wall['penalty']:g}" for wall in options.get(WALLS_KEY) or []
               if wall["penalty"] is not None and wall["penalty"] > default]
    hint = hint.replace(" (or dt_fixed)", "")
    hint = re.sub(r"\b(dt_safety|energy_balance_limit)\b", r"explicit_\1 (in solver.extra)", hint)
    if not raised:
        return hint
    return f"{' and '.join(raised)}, where the default is {default:g}: contact that stiff can make a run diverge, so lower it first. Otherwise: {hint}"


# ------------------------------------------------------------------------------------------ what the run found
def _report_of(seen: Mapping[str, Any]) -> dict[str, Any]:
    """What the contact object set up and found at the start, as plain data."""
    report = seen.get("report")
    if report is None or isinstance(report, dict):
        return dict(report or {})
    return report.to_dict() if hasattr(report, "to_dict") else {}


def _report(outcome: ExplicitResult) -> dict[str, Any]:
    return _report_of(outcome.contact)


def _at_nodes(outcome: ExplicitResult) -> bool:
    """Whether the run looked for contact at the surface nodes (scheme "nodes") and not at points inside the triangles."""
    return _report(outcome).get("scheme", "nodes") == "nodes"


def element_size(mesh: Mesh) -> float:
    """Edge length [m] of a regular tetrahedron with the volume of the smallest element."""
    return float((6.0 * math.sqrt(2.0) * np.abs(mesh.corner_volumes()).min()) ** (1.0 / 3.0))


def left_to_pairs(seen: Mapping[str, Any], study: StudySpec, options: Mapping[str, Any]) -> list[dict[str, Any]]:
    """What general contact left to the contact pairs beside it, as the contact object set it up (``left_to_pairs`` in its
    report): per side of a pair ``{"contact": the name of the pair, "faces": the CAD faces of general contact on that side,
    "not_against": the body ids of each part against which their nodes (or contact points) are not tested in general
    contact}``. Empty without general contact, without pairs, and where no face of a pair lies in general contact."""
    names = pair_names(study, options)
    if options.get(GENERAL_KEY) is None:
        return []
    surface = next((s for s in _report_of(seen).get("self_surfaces", []) if s["pair"] == len(names) - 1), {})
    return [{"contact": names[item["beside"]], "faces": [int(face) for face in item["faces"]],
             "not_against": [[int(body) for body in part] for part in item["bodies"]]} for item in surface.get("left_to_pairs", [])]


def _untested(mesh: Mesh, node_part: np.ndarray, left: Sequence[Mapping[str, Any]]) -> dict[tuple[int, int], dict[str, set[int]]]:
    """Of what general contact leaves to the pairs (``left_to_pairs``): per (part, other part) the CAD faces on the first
    part (``"faces"``) and their nodes (``"nodes"``) that general contact does not test against the other part."""
    out: dict[tuple[int, int], dict[str, set[int]]] = {}
    for item in left:
        for bodies in item["not_against"]:
            other = int(node_part[mesh.tets[mesh.tet_body == bodies[0]][0, 0]])
            for face in item["faces"]:
                on_face = mesh.face_nodes([face])
                for part in np.unique(node_part[on_face]):
                    entry = out.setdefault((int(part), other), {"faces": set(), "nodes": set()})
                    entry["faces"].add(int(face))
                    entry["nodes"].update(int(node) for node in on_face[node_part[on_face] == part])
    return out


def _distance(mesh: Mesh, study: StudySpec, options: Mapping[str, Any], index: int, points: np.ndarray,
              left: Sequence[Mapping[str, Any]] = ()) -> float | None:
    """About how far apart the two sides of pair ``index`` are [m]: the smallest distance between their nodes.

    General contact: over its own surface, the smallest distance between the nodes of one part and the nodes of another
    part that it tests them against. ``left`` (``left_to_pairs``) is what it leaves to the contact pairs: the faces of a
    pair lie on each other all the time, and that is not a distance general contact has to close."""
    from scipy.spatial import cKDTree

    sliding = sliding_pairs(study)
    if index < len(sliding):
        contact = sliding[index][1]
        sides = [mesh.face_nodes(list(contact.faces_a.ids)), mesh.face_nodes(list(contact.faces_b.ids))]
        trees = [cKDTree(points[nodes]) for nodes in sides if nodes.size]
        found = [float(trees[i].query(trees[j].data)[0].min()) for i in range(len(trees)) for j in range(i + 1, len(trees))]
        return min(found) if found else None
    label = part_labels(mesh)[1]
    faces = general_surface(mesh, options[GENERAL_KEY])
    skin = mesh.face_nodes(faces) if faces else np.zeros(0, dtype=np.int64)
    here = [int(part) for part in np.unique(label[skin])]
    if len(here) < 2:  # one part: it can only touch itself
        return None
    sides = {part: skin[label[skin] == part] for part in here}
    trees = {part: cKDTree(points[nodes]) for part, nodes in sides.items()}
    untested = _untested(mesh, label, left)
    found = []
    for part in here:
        for other in here:
            if part == other:
                continue
            tested = sides[part]
            if (part, other) in untested:
                tested = np.setdiff1d(tested, np.fromiter(untested[part, other]["nodes"], dtype=np.int64))
            if tested.size:
                found.append(float(trees[other].query(points[tested])[0].min()))
    return min(found) if found else None


def _time_to_meet(gap: float, closing: float, pull: float) -> float | None:
    """Seconds until a distance ``gap`` is closed at speed ``closing`` and acceleration ``pull``; None when it never is."""
    reach = closing * closing + 2.0 * pull * gap
    if reach < 0.0 or (closing <= 0.0 and pull <= 0.0):
        return None
    return 2.0 * gap / (closing + math.sqrt(reach)) if closing + math.sqrt(reach) > 0.0 else None


def _still_away(mesh: Mesh, wall: Mapping[str, Any], end: Any, name: str) -> tuple[float, str]:
    """How far the nearest part is from a wall at the last output step [m], and in words when it would get there."""
    nodes = wall_nodes(mesh, wall)
    gaps = wall_gaps(mesh.nodes[nodes] + end.node_fields["displacement"][nodes], wall, end.value)
    near = int(gaps.argmin())
    part = part_labels(mesh)[1]
    same = nodes[part[nodes] == part[nodes[near]]]  # the whole part, so that its vibration averages out
    normal = np.asarray(wall["normal"])
    closing = -float((end.node_fields["velocity"][same].mean(axis=0) - np.asarray(wall["velocity"])) @ normal)
    pull = -float(end.node_fields["acceleration"][same].mean(axis=0) @ normal)
    gap = float(gaps[near])
    wait = _time_to_meet(gap, closing, pull)
    more = "and does not move towards it" if wait is None else f"and closes at {closing:.3g} m/s: it needs about {wait:.3g} s more"
    return gap, f"{name}: the nearest part is still {gap:.3g} m away {more}"


def _made_check(outcome: ExplicitResult, mesh: Mesh, study: StudySpec, options: Mapping[str, Any]) -> Check:
    """Whether the surfaces met at all, when they first did, and how far apart the ones that did not still are."""
    seen, time = outcome.contact, np.asarray(outcome.contact["time"], dtype=np.float64)
    walls = options.get(WALLS_KEY) or []
    sides = [("wall", i, f"rigid wall '{wall['name']}'") for i, wall in enumerate(walls)]
    sides += [("pair", i, name) for i, name in enumerate(pair_names(study, options))]
    touched, apart = {}, []
    end = outcome.steps[-1] if outcome.steps else None
    left = left_to_pairs(seen, study, options)
    for kind, index, name in sides:
        met = _general_met(seen, index) if name == GENERAL_NAME else _in_contact(seen[f"{kind}_force"][:, index], seen[f"{kind}_impulse"][:, index])
        if met.any():
            touched[name] = float(time[int(np.argmax(met))])
            continue
        gap = None
        if end is not None:
            if kind == "wall":
                gap, text = _still_away(mesh, walls[index], end, name)
                apart.append((name, gap, text))
                continue
            gap = _distance(mesh, study, options, index, mesh.nodes + end.node_fields["displacement"], left)
        beside = " (what it leaves to the contact pairs is not counted)" if name == GENERAL_NAME and left else ""
        apart.append((name, gap, name + (f": the nearest nodes are still {gap:.3g} m apart{beside}" if gap is not None else "")))
    apart = [(name, gap, text[0].upper() + text[1:]) for name, gap, text in apart]
    details = {"first_contact": touched, "never_touched": {name: gap for name, gap, _ in apart}}
    if not touched:
        return Check(
            name=CHECK_MADE, status="warn", value=0.0, details=details,
            message=f"Nothing touched by {outcome.time_reached:.4g} s, so this run shows no impact. " + ". ".join(text for *_, text in apart)
                    + ". Make transient.duration longer, start the parts closer, or give them the speed they arrive with "
                      "(sqrt(2 g h) after a fall from height h).")
    first = min(touched.values())
    text = "First contact: " + "; ".join(f"{name} at {when:.4g} s" for name, when in touched.items()) + "."
    if apart:
        text += " Never touched: " + ". ".join(text for *_, text in apart) + "."
    return Check(name=CHECK_MADE, status="pass", value=first, unit="s", message=text, details=details)


def _step_check(outcome: ExplicitResult) -> Check:
    """What contact did to the stable time step."""
    report = _report(outcome)
    alone = float(outcome.info.get("stable_dt_elements", 0.0))
    at_start = outcome.stable_dt_estimate / alone if alone > 0.0 else 1.0
    worst = 1.0 / math.sqrt(1.0 + float(np.max(outcome.contact["frequency_ratio"])))  # the most contact asked for in any step
    share = min(at_start, worst, 1.0)
    penalty = max((float(p) for p in report.get("penalty", [])), default=0.0)
    text = (f"Contact (largest penalty {penalty:g}) leaves {100 * share:.3g} % of the stable time step the elements alone allow "
            f"({alone:.3g} s at the start)")
    slow = share < CONTACT_STEP_PASS
    if slow:
        text += (f": the run takes about {1.0 / share:.2g} times as many steps as it would without contact. A stiff penalty does this; lower "
                 f"solver.extra['{CONTACT_PREFIX}penalty'] (or the 'penalty' of a wall in solver.extra['{WALLS_KEY}']) as long as the check '{CHECK_PENETRATION}' still passes")
    return Check(name=CHECK_STEP, status="warn" if slow else "pass", value=share, limit=CONTACT_STEP_PASS, message=text + ".",
                 details={"penalty": penalty, "stable_dt_elements": alone, "stable_dt_start": outcome.stable_dt_estimate})


def contact_checks(outcome: ExplicitResult, mesh: Mesh, study: StudySpec, options: Mapping[str, Any]) -> list[Check]:
    """Whether contact was made, what it did to the step, penetration, energy created or lost, and nodes that went through."""
    seen = outcome.contact
    if not seen or not len(seen["time"]):
        return []
    checks = [_made_check(outcome, mesh, study, options), _step_check(outcome)]
    if not np.any(seen["active"]) and not np.any(seen["released"]) and not np.any(outcome.energy["contact_penalty"]):
        return checks  # nothing met: the checks below would pass on nothing
    size, depth = element_size(mesh), float(np.max(seen["max_penetration"]))
    share = depth / size
    checks += [Check(
        name=CHECK_PENETRATION, status="pass" if share <= PENETRATION_PASS else "warn", value=share, limit=PENETRATION_PASS,
        message=f"Contact surfaces went into each other by {depth:.3g} m at most, {100 * share:.2g} % of the smallest element "
                f"({size:.3g} m). Penalty contact needs a small penetration to push back"
                + ("." if share <= PENETRATION_PASS else ": this one is large; either the penalty is too soft for this impact (raise "
                f"solver.extra['{CONTACT_PREFIX}penalty']) or the mesh is too coarse where the parts meet."),
        details={"max_penetration": depth, "smallest_element": size})]
    energy = outcome.energy
    scale = max(float(np.max(np.abs(energy[key]))) for key in ("kinetic", "internal", "external"))
    error = float(np.max(np.abs(energy["contact_energy_error"])))
    part = error / scale if scale > 0.0 else 0.0
    advice = "" if part <= CONTACT_ENERGY_PASS else (
        f" That is much: lower solver.extra['{CONTACT_PREFIX}penalty'] (stiff contact is resolved by too few steps) or 'explicit_dt_safety'.")
    checks.append(Check(
        name=CHECK_CONTACT_ENERGY, status="pass" if part <= CONTACT_ENERGY_PASS else "warn", value=part, limit=CONTACT_ENERGY_PASS,
        message=f"Contact created or lost {error:.3g} J at most, {100 * part:.2g} % of the largest energy in the run: the work of the "
                "contact forces against what the penalty springs store, friction dissipates and moving walls put in." + advice,
        details={"energy_error": error, "friction_dissipated": float(energy["contact_friction"][-1]),
                 "stored_at_end": float(energy["contact_penalty"][-1]), "wall_work": float(energy["contact_wall_work"][-1])}))
    released = int(np.max(seen["released"]))
    checks.append(Check(
        name=CHECK_RELEASED, status="warn" if released else "pass", value=float(released), limit=0.0,
        message=(f"{released} {_places(_report(outcome).get('scheme'))} went deeper than the cut-off depth of contact and got no force: they are passing through a "
                 f"surface, and the result near them is wrong. Raise solver.extra['{CONTACT_PREFIX}penalty']; a thin part also needs more "
                 "than one element through its thickness."
                 if released else "No node went through a contact surface."),
        details={"released": released}))
    friction = largest_friction(study, options)
    if not _at_nodes(outcome) and friction > 0.0:
        checks.append(Check(
            name=CHECK_POINT_FRICTION, status="warn", value=friction, limit=0.0,
            message=(f"Friction ({friction:g}) with contact at points ({CONTACT_PREFIX}scheme 'points') is not reliable close to the angle at which a "
                     "part starts to slip: a damped block at 1.05 times that angle slid 3.4 times too fast, and an undamped one can slip from 0.8 "
                     f"times the angle on. Take 'points' for the stress at a contact, and 'nodes' (the default) for whether and how far parts slide."),
            details={"friction": friction}))
    steady = _steady_check(outcome, study, options)
    if steady is not None:
        checks.append(steady)
    return checks


def _swing(force: np.ndarray, impulse: np.ndarray, time: np.ndarray) -> tuple[float, float, int] | None:
    """How far the force of one wall or pair at single records lies from its moving mean: the share, the window of that
    mean in s and the records judged; None when too few records carry force.

    The moving mean of a record is the gain in impulse over ``FORCE_WINDOW_RECORDS`` record intervals around it, which is the
    true mean however the force chatters between records. The share is the distance that ``FORCE_SWING_QUANTILE`` percent of
    the records stay within, over the largest moving mean: one spike at first contact does not move it, a contact that
    chatters all the time does.
    """
    count, half = time.size, FORCE_WINDOW_RECORDS // 2
    if count < FORCE_SWING_MIN_RECORDS:
        return None
    low = np.clip(np.arange(count) - half, 0, count - 1)
    high = np.clip(np.arange(count) + FORCE_WINDOW_RECORDS - half, 0, count - 1)
    span = time[high] - time[low]
    mean = (impulse[high] - impulse[low]) / span[:, None]
    size = np.linalg.norm(mean, axis=1)
    top = float(size.max())
    carrying = size >= FORCE_SWING_FLOOR * top
    if not top > 0.0 or int(carrying.sum()) < FORCE_SWING_MIN_RECORDS:
        return None
    away = np.linalg.norm(force - mean, axis=1)[carrying] / top
    return float(np.percentile(away, FORCE_SWING_QUANTILE)), float(np.median(span[carrying])), int(carrying.sum())


def fitting_alpha(outcome: ExplicitResult) -> tuple[float, float] | None:
    """A ``transient.rayleigh_alpha`` (1/s, one significant digit) that damps the slowest motion of the part with the ratio
    ``QUASI_STATIC_DAMPING_RATIO``, and the frequency (Hz) it was sized for; None when the run does not tell.

    The frequency is a Rayleigh quotient of the stored state that moved most: twice its elastic energy over its mass
    (scaled mass included) times the mean square displacement of its nodes. An estimate, good for sizing a damping.
    """
    stored, time = np.asarray(outcome.energy.get("strain", ())), np.asarray(outcome.energy.get("time", ()))
    if not outcome.steps or not stored.size:
        return None
    moved, at = max((float((step.node_fields["displacement"] ** 2).sum(axis=1).mean()), float(step.value)) for step in outcome.steps)
    energy = float(np.interp(at, time, stored))
    if not (moved > 0.0 and energy > 0.0 and outcome.mass_total > 0.0):
        return None
    omega = math.sqrt(2.0 * energy / (outcome.mass_total * moved))
    return float(f"{2.0 * QUASI_STATIC_DAMPING_RATIO * omega:.1g}"), omega / (2.0 * math.pi)


def _steady_check(outcome: ExplicitResult, study: StudySpec, options: Mapping[str, Any]) -> Check | None:
    """Whether the forces of walls and pairs at single records stay near their moving mean. The share of kinetic energy does
    not see a contact that chatters: its energy is small, its force at one instant is not."""
    seen, time = outcome.contact, np.asarray(outcome.contact["time"], dtype=np.float64)
    sides = [(f"rigid wall '{wall['name']}'", np.asarray(seen["wall_force"])[:, i], np.asarray(seen["wall_impulse"])[:, i])
             for i, wall in enumerate(options.get(WALLS_KEY) or [])]
    # of general contact the rows of its pairs of parts: its own row is a sum that cancels
    sides += [(row.name, row.force, row.impulse) for row in pair_rows(outcome, study, options) if row.force is not None]
    judged = {}
    for name, force, impulse in sides:
        swing = _swing(force, impulse, time)
        if swing is not None:
            judged[name] = swing
    if not judged:
        return None
    name, (share, window, records) = max(judged.items(), key=lambda item: item[1][0])
    steady = share <= FORCE_SWING_PASS
    text = (f"The force of {name} at single records stays within {100 * share:.2g} % of the largest averaged force around its moving "
            f"mean over {window:.3g} s, for {FORCE_SWING_QUANTILE:g} % of the {records} records with contact (passes up to "
            f"{100 * FORCE_SWING_PASS:g} %).")
    details: dict[str, Any] = {"swing": {key: value[0] for key, value in judged.items()}, "window": window, "records": records}
    if not steady:
        text += (" The contact chatters: its penalty springs ring, so a force, a reaction or a stress read at one instant can be far "
                 "from what the part carries, and the share of kinetic energy does not show it. Quote forces as averages over a "
                 "window (summary['wall_force_max'] and 'window_force' of each wall and pair), not from one record or one stored time.")
        if study.type == "quasi_static":
            fit, now = fitting_alpha(outcome), float(study.transient.rayleigh_alpha)
            details.update(rayleigh_alpha=now, rayleigh_alpha_suggested=fit[0] if fit else None)
            if fit is not None and now < fit[0]:
                text += (f" Damping by mass calms it in a quasi-static event: set transient.rayleigh_alpha to about {fit[0]:g} 1/s"
                         + (f" (it is {now:g} now)" if now > 0.0 else "") + f", a damping ratio of {QUASI_STATIC_DAMPING_RATIO:g} for the "
                         f"slowest motion of the part, estimated at {fit[1]:.2g} Hz with the scaled mass.")
            else:
                text += (" Damping by mass (transient.rayleigh_alpha" + (f", {now:g} 1/s now" if now > 0.0 else "") + ") calms it in a "
                         "quasi-static event; so do more steps (solver.extra['explicit_quasi_static_steps']).")
    return Check(name=CHECK_FORCE_STEADY, status="pass" if steady else "warn", value=share, limit=FORCE_SWING_PASS, unit="1",
                 message=text, details=details)


def largest_friction(study: StudySpec, options: Mapping[str, Any]) -> float:
    """The largest friction coefficient that acts in the run: contact pairs, general contact and rigid walls."""
    general = options.get(GENERAL_KEY)
    return max([float(c.friction) for c in study.contacts if c.kind == "frictional"]
               + [float(general["friction"]) if general else 0.0] + [float(w["friction"]) for w in options.get(WALLS_KEY) or []])


def gap_checks(outcome: ExplicitResult, mesh: Mesh, study: StudySpec, options: Mapping[str, Any], parts: Sequence[Sequence[int]],
               node_part: np.ndarray) -> list[Check]:
    """What contact between parts cannot see (``contact_gaps``): flush edges in general contact, and edges found inside another part."""
    pairs = sorted(parts_in_contact(mesh, study, options, parts, node_part))
    if not pairs:
        return []
    from fea.explicit.contact_gaps import CROSSED_SHARE, crossed_edges, flush_edges

    checks = []
    nodes = _at_nodes(outcome)
    if options.get(GENERAL_KEY) is not None and nodes:  # contact points lie inside the triangles: none is on an edge
        # Between two parts the faces whose nodes general contact leaves to a pair of those two parts are not counted: that
        # pair holds their rims. Against any other part the rim of such a face is an edge like any other.
        held = _untested(mesh, node_part, left_to_pairs(outcome.contact, study, options))
        named = bool(held)
        groups: dict[frozenset[int], list[tuple[int, int]]] = {}
        for a, b in pairs:
            faces = held.get((a, b), {}).get("faces", set()) | held.get((b, a), {}).get("faces", set())
            groups.setdefault(frozenset(faces), []).append((a, b))
        flush = sorted((edge for faces, some in groups.items() for edge in flush_edges(mesh, node_part, some, left_out=sorted(faces))),
                       key=lambda edge: edge.bodies)
        shown = "; ".join(f"bodies {f.bodies[0]} and {f.bodies[1]} ({f.nodes} nodes, one at {_triple(f.place)} m)" for f in flush[:6])
        checks.append(Check(
            name=CHECK_FLUSH, status="warn" if flush else "pass", value=float(len(flush)), limit=0.0,
            message=(f"{len(flush)} pair(s) of bodies have edges that lie flush with each other: {shown}{'; ...' if len(flush) > 6 else ''}. "
                     "General contact gives the nodes on such an edge no force: the parts sink into each other there, and the joint comes "
                     "out too soft. Name the touching faces as contact pairs in study.contacts: a named pair holds these nodes, and "
                     "general contact stays on for everything else, the faces of the pair against any other part included."
                     if flush else "No two bodies start with edges that lie flush with each other, which general contact would not hold"
                     + (" (the faces of the contact pairs are held by their pairs where the two parts of a pair meet)." if named else ".")),
            details={"pairs": [{"bodies": list(f.bodies), "nodes": f.nodes, "place": list(f.place)} for f in flush]}))
    depth = float(np.max(outcome.contact["max_penetration"])) if len(outcome.contact.get("time", ())) else 0.0
    zero = np.zeros((mesh.n_nodes, 3))
    at = [(0.0, lambda: zero)] if not outcome.steps or outcome.steps[0].value > 0.0 else []
    at += [(float(step.value), lambda step=step: step.node_fields["displacement"]) for step in outcome.steps]
    found = crossed_edges(mesh, node_part, pairs, at, penetration=depth, device=outcome.device)
    looked = f"{found.times_checked} stored output time(s)"
    if found.times_found:
        text = (f"An edge of body {found.body} was found {found.depth:.3g} m deep inside body {found.inside} at t = {found.time:.6g} s, near "
                f"{_triple(found.place)} m, with both ends of that piece of edge outside: {100 * found.share:.2g} % of the element edge there. "
                f"Contact compares {'nodes' if nodes else 'points of one surface'} with the faces of the other, so two edges that cross push on "
                f"each other only once a {'node' if nodes else 'contact point'} arrives. Edges were crossed at "
                f"{found.times_found} of {looked}, first at {found.first_time:.6g} s: the parts met later and softer than they should. Use smaller "
                "elements on the edges that meet, or round these edges in the geometry.")
    else:
        text = (f"No edge was found crossing another part at the {looked} (deeper than {100 * CROSSED_SHARE:g} % of an element "
                "edge and twice the contact penetration). What happened between these times was not looked at.")
    checks.append(Check(
        name=CHECK_CROSSED, status="warn" if found.times_found else "pass", value=found.share or 0.0, limit=CROSSED_SHARE, message=text,
        details={"times_checked": found.times_checked, "times_found": found.times_found, "body": found.body, "inside": found.inside,
                 "depth": found.depth, "time": found.time, "first_time": found.first_time, "place": list(found.place) if found.place else None}))
    return checks


def _in_contact(force: np.ndarray, impulse: np.ndarray) -> np.ndarray:
    """Per record of one wall or pair ((n, 3) each): whether it carried force there or at any time since the record before."""
    met = np.asarray(force).any(axis=1)
    met[1:] |= np.diff(np.asarray(impulse), axis=0).any(axis=1)  # a blow that begins and ends between two records
    return met


#: Why general contact has no force in the summary, when it has none: its force is recorded part by part, and here it was not.
NO_GENERAL_FORCE = ("general contact is one surface against itself: what one part feels and what the other feels are in the same sum and "
                    "cancel, so its force is recorded for each pair of parts instead. Here it is not: {why}. For the force between two "
                    "parts, name their faces as a contact pair in study.contacts")
#: How the force of general contact in the summary was summed.
GENERAL_FORCE_SUMMED = (
    "General contact is one surface against itself, so its force is given for each pair of parts that touched (a part is a body, or "
    "bodies that share nodes). At every time step the forces of all contacts between a {place} of one part and a face of the other "
    "are added up, as the force on the first-named part from the second; the impulse is that force summed over all time steps. A "
    "contact of a part with itself is in none of these forces: its two sides are one part, so its forces cancel.")
#: The name of the one row of general contact in the summary when no two of its parts touched: a row of zeros.
GENERAL_NONE_MET = f"{GENERAL_NAME}: no two parts touched"


def _general_parts(seen: Mapping[str, Any], pair: int) -> tuple[list[int], list[int]] | None:
    """Of the force a surface against itself was recorded with part by part: the rows of pairs of parts and the parts
    touching themselves that belong to surface pair ``pair``. None when the contact object did not record it so."""
    parts = seen.get("parts")
    if parts is None or not any(surface["pair"] == pair and surface["parts"] for surface in _report_of(seen).get("self_surfaces", [])):
        return None
    return ([i for i, row in enumerate(parts["rows"]) if row["pair"] == pair],
            [i for i, row in enumerate(parts["within"]) if row["pair"] == pair])


def _general_met(seen: Mapping[str, Any], pair: int) -> np.ndarray:
    """Per record: whether general contact (surface pair ``pair``) carried force there or since the record before.

    Recorded part by part: any contact at work, between two parts or within one. Else its one row, a sum that nearly
    cancels and can cancel exactly, so when it is the only contact of the run the number of contacts at work counts too."""
    found = _general_parts(seen, pair)
    if found is not None:
        parts, (rows, own) = seen["parts"], found
        met = (np.asarray(parts["active"])[:, rows] > 0).any(axis=1) | (np.asarray(parts["within_active"])[:, own] > 0).any(axis=1)
        met[1:] |= np.diff(np.asarray(parts["impulse"])[:, rows], axis=0).any(axis=(1, 2))
        met[1:] |= np.diff(np.asarray(parts["within_impulse"])[:, own], axis=0).any(axis=1)
        return met
    met = _in_contact(seen["pair_force"][:, pair], seen["pair_impulse"][:, pair])
    alone = not seen["wall_force"].shape[1] and seen["pair_force"].shape[1] == 1
    return met | (np.asarray(seen["active"]) > 0) if alone else met


def bodies_text(bodies: Sequence[int]) -> str:
    """A part in words: "body 2", or "bodies [2, 3]" for bodies that share nodes."""
    return f"bodies {list(bodies)}" if len(bodies) > 1 else f"body {bodies[0]}"


@dataclass(frozen=True, eq=False)
class PairRow:
    """One row of the pair forces of a study's result: a contact pair of the study, or general contact between two parts."""

    name: str
    force: np.ndarray | None  # (records, 3) N on side a (the first part) from side b (the second); None: not recorded
    impulse: np.ndarray | None  # (records, 3) N s since the start
    met: np.ndarray  # (records,) whether it carried force at the record or since the one before
    more: dict[str, Any]  # what the summary says of this row beside its numbers


def pair_rows(outcome: ExplicitResult, study: StudySpec, options: Mapping[str, Any]) -> list[PairRow]:
    """The rows in which the result of a study gives the forces between surfaces: one per contact pair of the study, in
    their order, then those of general contact.

    General contact has a row for each pair of parts that touched (``ExplicitResult.contact["parts"]``), named after their
    bodies, or one row of zeros named ``GENERAL_NONE_MET`` when no two parts met; if a part touched itself meanwhile, the
    ``note`` of that row says so (that is contact, but no force between two parts). Where its force was not recorded part
    by part (it lies on one part only, or on too many) it has one row named ``GENERAL_NAME`` without numbers and with the
    reason in ``why_no_force``."""
    seen = outcome.contact
    names = pair_names(study, options)
    force, impulse = np.asarray(seen["pair_force"]), np.asarray(seen["pair_impulse"])
    rows = [PairRow(name, force[:, i], impulse[:, i], _in_contact(force[:, i], impulse[:, i]), {})
            for i, name in enumerate(names) if name != GENERAL_NAME]
    if options.get(GENERAL_KEY) is None:
        return rows
    pair = len(names) - 1
    found = _general_parts(seen, pair)
    if found is None:
        why = next((surface.get("why_not") for surface in _report_of(seen).get("self_surfaces", []) if surface["pair"] == pair), "")
        return [*rows, PairRow(GENERAL_NAME, None, None, _general_met(seen, pair),
                               {"why_no_force": NO_GENERAL_FORCE.format(why=why or "the contact of this run does not record it")})]
    parts = seen["parts"]
    for i in found[0]:
        row = parts["rows"][i]
        between, summed = np.asarray(parts["force"])[:, i], np.asarray(parts["impulse"])[:, i]
        met = _in_contact(between, summed) | (np.asarray(parts["active"])[:, i] > 0)
        rows.append(PairRow(f"{GENERAL_NAME}: {bodies_text(row['bodies_a'])} and {bodies_text(row['bodies_b'])}", between, summed, met,
                            {"bodies_a": list(row["bodies_a"]), "bodies_b": list(row["bodies_b"])}))
    if not found[0]:  # no two parts met: zeros, as a contact pair that never touched, under a name that says what the row is
        nothing = np.zeros((len(seen["time"]), 3))
        own = [bodies_text(parts["within"][i]["bodies"]) for i in found[1]]
        note = {"note": f"{' and '.join(own).capitalize()} touched {'itself' if len(own) == 1 else 'themselves'} in general contact: that is "
                        "contact, but no force between two parts (summary['contact']['general']['within'] has it)"} if own else {}
        rows.append(PairRow(GENERAL_NONE_MET, nothing, nothing, np.zeros(len(seen["time"]), dtype=bool), note))
    return rows


def general_summary(outcome: ExplicitResult, study: StudySpec, options: Mapping[str, Any]) -> dict[str, Any] | None:
    """What the summary says of general contact as a whole (``summary["contact"]["general"]``); None without it.

    ``left_to_pairs``: what it leaves to the contact pairs of the study, as the contact object set it up (the function of
    that name; empty when it leaves nothing). ``parts``: the bodies of each part
    it lies on, and ``how_summed`` how its force between them was added up (both None when it was not, with the reason
    in ``why_no_force``). ``within``: the parts that touched themselves, each with the largest sum of the sizes of the
    forces of those contacts (``peak_force_sum``, N, at ``peak_time``), the time integral of that sum (``impulse_sum``, N
    s), the most contacts at one record and the first and last record with such a contact."""
    general = options.get(GENERAL_KEY)
    if general is None or not outcome.contact or not len(outcome.contact["time"]):
        return None
    seen, time = outcome.contact, np.asarray(outcome.contact["time"], dtype=np.float64)
    pair = len(pair_names(study, options)) - 1
    met = np.flatnonzero(_general_met(seen, pair))
    surface = next((s for s in _report_of(seen).get("self_surfaces", []) if s["pair"] == pair), {})
    out: dict[str, Any] = {
        "name": GENERAL_NAME, "left_to_pairs": left_to_pairs(seen, study, options),
        "first_contact": float(time[met[0]]) if met.size else None, "last_contact": float(time[met[-1]]) if met.size else None,
        "parts": None, "how_summed": None, "why_no_force": None, "within": []}
    found = _general_parts(seen, pair)
    if found is None:
        return out | {"why_no_force": NO_GENERAL_FORCE.format(why=surface.get("why_not") or "the contact of this run does not record it")}
    parts = seen["parts"]
    out |= {"parts": [list(part) for part in surface["parts"]],
            "how_summed": GENERAL_FORCE_SUMMED.format(place="node" if _at_nodes(outcome) else "contact point")}
    for i in found[1]:
        size, count = np.asarray(parts["within_force"])[:, i], np.asarray(parts["within_active"])[:, i]
        top = int(size.argmax())
        own = np.flatnonzero((count > 0) | np.concatenate([[False], np.diff(np.asarray(parts["within_impulse"])[:, i]) != 0.0]))
        out["within"].append({
            "bodies": list(parts["within"][i]["bodies"]), "peak_force_sum": float(size[top]), "peak_time": float(time[top]),
            "impulse_sum": float(np.asarray(parts["within_impulse"])[-1, i]), "max_active": int(count.max()),
            "first_contact": float(time[own[0]]) if own.size else None, "last_contact": float(time[own[-1]]) if own.size else None})
    return out


def _window_force(impulse: np.ndarray, time: np.ndarray) -> tuple[float, float, float] | None:
    """The largest force of one wall or pair averaged over ``FORCE_WINDOW_RECORDS`` record intervals: its size in N, the
    middle of that window and its length in s. None with a single record.

    The average is the gain in impulse over the window, so it holds however the force chatters between two records."""
    reach = min(FORCE_WINDOW_RECORDS, time.size - 1)
    if reach < 1:
        return None
    span = time[reach:] - time[:-reach]
    mean = np.linalg.norm(impulse[reach:] - impulse[:-reach], axis=1) / span
    top = int(mean.argmax())
    return float(mean[top]), float(0.5 * (time[top] + time[top + reach])), float(span[top])


def pair_history(rows: Sequence[PairRow], keep: Any, what: str) -> list[Any]:
    """The pair forces (``what`` "force") or impulses ("impulse") of the summary's history at the records ``keep``: per record
    a row per entry of ``summary["contact"]["pairs"]``. A row that was not recorded holds None three times; when no row
    was, every record is None."""
    if rows and all(row.force is None for row in rows):
        return [None] * len(keep)
    blank = np.full((len(rows[0].met) if rows else 0, 3), np.nan)
    table = np.stack([blank if row.force is None else getattr(row, what) for row in rows], axis=1)[keep] if rows else np.zeros((len(keep), 0, 3))
    return [[[None if np.isnan(x) else float(x) for x in vector] for vector in record] for record in table]


def step_pair_force(rows: Sequence[PairRow], time: np.ndarray, at: float) -> list[Any] | None:
    """The pair forces of the stored step at time ``at``, a row per entry of ``summary["contact"]["pairs"]`` (None: no row
    was recorded, or the step has no record)."""
    index = int(np.searchsorted(time, at))
    if index >= len(time) or time[index] != at:
        return None
    return pair_history(rows, [index], "force")[0]


def _peaks(force: np.ndarray, impulse: np.ndarray, time: np.ndarray, names: Sequence[str],
           touched: Sequence[np.ndarray] | None = None) -> list[dict[str, Any]]:
    """Largest force, impulse and times of contact of each wall or pair. ``peak_force`` is the largest force at a record;
    ``peak_mean_force`` the largest mean force between two records (the gain in impulse over the time between them), which
    does not depend on where in a chattering contact the records fall; ``window_force`` the largest mean over
    ``FORCE_WINDOW_RECORDS`` record intervals, with the middle ``window_time`` and the length ``window`` of that window (the
    force to quote: a single record, and the first interval of a contact, hold the spike of the penalty springs).
    ``first_contact`` and ``last_contact`` are the first and the last record with contact (None: it never touched), so they
    are late by up to one record interval. ``touched``: per wall or pair, the records with contact where the caller knows
    them better than force and impulse tell."""
    out = []
    steps = np.diff(time)
    for index in range(force.shape[1]):
        size = np.linalg.norm(force[:, index], axis=1)
        top = int(size.argmax())
        met = np.flatnonzero(_in_contact(force[:, index], impulse[:, index]) if touched is None else touched[index])
        window = _window_force(impulse[:, index], time) or (float(size[top]), float(time[top]), 0.0)
        out.append({
            "name": names[index] if index < len(names) else str(index), "peak_force": float(size[top]),
            "peak_force_vector": force[top, index].tolist(), "peak_time": float(time[top]),
            "peak_mean_force": float((np.linalg.norm(np.diff(impulse[:, index], axis=0), axis=1) / steps).max()) if time.size > 1 else 0.0,
            "window_force": window[0], "window_time": window[1], "window": window[2],
            "impulse": impulse[-1, index].tolist(),
            "first_contact": float(time[met[0]]) if met.size else None, "last_contact": float(time[met[-1]]) if met.size else None,
        })
    return out


def contact_summary(outcome: ExplicitResult, study: StudySpec, options: Mapping[str, Any], keep: np.ndarray) -> dict[str, Any]:
    """Summary entries of a run with contact: ``contact`` (headline numbers) and ``contact_history`` (the records in ``keep``).

    ``contact["pairs"]`` has the rows of ``pair_rows``: the contact pairs of the study, then general contact between each two
    parts that touched; ``contact_history["pair_force"]`` and ``["pair_impulse"]`` have a column for each of these rows.
    ``contact["general"]`` (with general contact only) is ``general_summary``."""
    seen = outcome.contact
    if not seen or not len(seen["time"]):
        return {}
    time = np.asarray(seen["time"], dtype=np.float64)
    walls = [w["name"] for w in options.get(WALLS_KEY) or []]
    energy = outcome.energy
    rows = pair_rows(outcome, study, options)
    pairs = []
    for row in rows:
        if row.force is None:  # general contact that was not recorded part by part: its one row is a sum that cancels
            met = np.flatnonzero(row.met)
            pairs.append({"name": row.name, **dict.fromkeys(("peak_force", "peak_force_vector", "peak_time", "peak_mean_force", "window_force",
                                                             "window_time", "window", "impulse")),
                          "first_contact": float(time[met[0]]) if met.size else None, "last_contact": float(time[met[-1]]) if met.size else None,
                          **row.more})
        else:
            pairs.append(_peaks(row.force[:, None], row.impulse[:, None], time, [row.name], [row.met])[0] | row.more)
    headline = {
        "walls": _peaks(seen["wall_force"], seen["wall_impulse"], time, walls), "pairs": pairs,
        "impulse_every_step": bool(seen["impulse_every_step"]),
        "max_penetration": float(np.max(seen["max_penetration"])), "max_active": int(np.max(seen["active"])),
        "released": int(np.max(seen["released"])), "energy_error": float(np.max(np.abs(energy["contact_energy_error"]))),
        "friction_dissipated": float(energy["contact_friction"][-1]), "frequency_ratio": float(np.max(seen["frequency_ratio"])),
        "records": int(time.size), "record_interval": float(np.median(np.diff(time))) if time.size > 1 else 0.0,
        "setup": _report(outcome),
    }
    general = general_summary(outcome, study, options)
    if general is not None:
        headline["general"] = general
    history = {key: np.asarray(seen[key])[keep].tolist() for key in CONTACT_UNITS if key not in ("pair_force", "pair_impulse")}
    history["pair_force"], history["pair_impulse"] = pair_history(rows, keep, "force"), pair_history(rows, keep, "impulse")
    out = {"contact": headline, "contact_history": history, "contact_units": dict(CONTACT_UNITS)}
    if headline["walls"]:
        out["wall_force_max"] = wall_force_max(headline["walls"])
    return out


def _newtons(value: float) -> str:
    return f"{float(f'{value:.4g}'):,.10g} N"


def wall_force_max(walls: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """The largest force a rigid wall carried: ``{"value": N, "peak": N, "time": s, "wall": name, "window": s, "text": sentence}``.

    ``value`` is the largest force averaged over a short window, ``window`` s long with ``time`` its middle (``window_force``
    of ``_peaks``); ``peak`` is the largest force at a single record of that wall, which at first contact is a spike of the
    penalty springs and not a force the wall carried. Both come from the records of the wall forces, which are far finer
    than the stored output times: a blow that begins and ends between two output times is in them. ``time`` is None when
    nothing touched a wall; ``window`` is 0 when the run has a single record, and ``value`` is then that record.
    """
    top = max(walls, key=lambda wall: (wall.get("window_force", wall["peak_force"]), wall["peak_force"]))
    peak = float(top["peak_force"])
    others = f" (the largest of {len(walls)} walls)" if len(walls) > 1 else ""
    if peak <= 0.0:
        what = f"rigid wall '{top['name']}'" if len(walls) == 1 else f"any of the {len(walls)} rigid walls"
        return {"value": 0.0, "peak": 0.0, "time": None, "wall": top["name"], "window": 0.0, "text": f"Nothing touched {what} during the run."}
    window = float(top.get("window", 0.0))
    if not window > 0.0:
        return {"value": peak, "peak": peak, "time": float(top["peak_time"]), "wall": top["name"], "window": 0.0,
                "text": f"Rigid wall '{top['name']}' carried {_newtons(peak)} at t = {top['peak_time']:.4g} s{others}: the one record of "
                        "the wall force there is, so it is not an average and may be a spike of the contact."}
    value, when = float(top["window_force"]), float(top["window_time"])
    over = peak / value - 1.0 if value > 0.0 else math.inf
    single = f"the largest single record, {_newtons(peak)} at t = {top['peak_time']:.4g} s, "
    if over > FORCE_SWING_PASS:
        single += f"is a spike of the contact ({100 * over:.0f} % above that average) and not a force the wall carried for any length of time"
    elif over < -FORCE_SWING_PASS:
        single += "lies below that average, because the records are single instants of a force that chatters between them"
    else:
        single += f"is within {100 * abs(over):.2g} % of that average, so the contact did not spike"
    return {"value": value, "peak": peak, "time": when, "wall": top["name"], "window": window,
            "text": f"Rigid wall '{top['name']}' carried {_newtons(value)} at most, averaged over {window:.3g} s around t = {when:.4g} s"
                    f"{others}; {single}."}


def extreme_records(outcome: ExplicitResult) -> set[int]:
    """Records the thinned history must keep: the deepest penetration, and of every wall and pair the largest force, the
    largest and smallest value of each force component, the ends of the steepest rise in impulse, and the first and last contact."""
    seen = outcome.contact
    if not seen or not len(seen["time"]):
        return set()
    must = {int(np.argmax(seen["max_penetration"]))}
    steps = np.diff(np.asarray(seen["time"], dtype=np.float64))
    series = [(seen["wall_force"], seen["wall_impulse"]), (seen["pair_force"], seen["pair_impulse"])]
    if seen.get("parts") is not None:  # one surface against itself: its forces between parts
        series.append((np.asarray(seen["parts"]["force"]), np.asarray(seen["parts"]["impulse"])))
    for force, impulse in series:
        for index in range(force.shape[1]):
            of = force[:, index]
            must.update(int(i) for i in (np.linalg.norm(of, axis=1).argmax(), *of.argmax(axis=0), *of.argmin(axis=0)))
            if steps.size:
                steepest = int((np.linalg.norm(np.diff(impulse[:, index], axis=0), axis=1) / steps).argmax())
                must.update((steepest, steepest + 1))
            met = np.flatnonzero(_in_contact(of, impulse[:, index]))
            if met.size:
                must.update((int(met[0]), int(met[-1])))
    return must


def contact_statements(outcome: ExplicitResult, study: StudySpec, options: Mapping[str, Any], mesh_bodies: Sequence[int]) -> list[tuple[str, str]]:
    """(text, source) of what the run assumed about contact; ``mesh_bodies``: the body ids of the mesh."""
    report = _report(outcome)
    pairs, general, walls = sliding_pairs(study), options.get(GENERAL_KEY), options.get(WALLS_KEY) or []
    where = []
    if pairs:
        where.append(f"the {len(pairs)} contact pair(s) of the study")
    if general is not None:
        where.append("every outer face against every other and against itself"
                     + (f" (bodies {general['bodies']})" if general["bodies"] is not None else "")
                     + f", friction coefficient {general['friction']:g} ({given_as(study, 'general_contact', GENERAL_KEY)})")
    if walls:
        where.append(f"{len(walls)} rigid wall(s)")
    out = [(f"Contact acts between {' and '.join(where)}. Surfaces that are not named pass through each other and through themselves.",
            "engine" if general is None else "owner")]
    if general is not None and pairs:
        left = left_to_pairs(outcome.contact, study, options)
        place = "nodes" if _at_nodes(outcome) else "contact points"
        if left:
            listed = "; ".join(f"the {place} of CAD face(s) {item['faces']} are not tested against "
                               f"{' and '.join(bodies_text(part) for part in item['not_against'])} ({item['contact']} holds them there)" for item in left)
            out.append((f"General contact keeps every outer face, those of the contact pairs too: a part outside a pair that meets a face "
                        f"of the pair is held by general contact. It leaves to each pair only what that pair holds, so that nothing is "
                        f"pushed twice: {listed}. Between the two parts of a pair these {place} are held by the pair alone, with its "
                        f"friction, and against the pair's faces alone: one that slides off them and goes behind another face of that "
                        "part is not held.", "engine"))
        else:
            out.append(("No face of the contact pairs of the study lies in general contact, so general contact leaves nothing to them.", "engine"))
    whole = general_summary(outcome, study, options) if general is not None else None
    if whole is not None and whole["how_summed"]:
        out.append((whole["how_summed"], "engine"))
        for own in whole["within"]:
            out.append((f"{bodies_text(own['bodies']).capitalize()} touched itself in general contact ({own['max_active']} contact(s) at most, "
                        f"their forces {own['peak_force_sum']:.3g} N at most when their sizes are added up): that is in no force between "
                        "two parts.", "engine"))
    elif whole is not None:
        out.append((whole["why_no_force"][0].upper() + whole["why_no_force"][1:] + ".", "engine"))
    depth = float(np.max(outcome.contact["max_penetration"])) if len(outcome.contact.get("time", ())) else 0.0
    penalty = sorted({float(p) for p in report.get("penalty", [])})
    stated = f" (penalty {', '.join(f'{p:g}' for p in penalty)} of the element stiffness scale)" if penalty else ""
    out.append((f"Contact is by a penalty method{stated}: surfaces push back in proportion to how far they have gone into each other "
                f"({depth:.3g} m at most here), and each lowers the stable time step a little.", "engine"))
    if _at_nodes(outcome):
        out.append(("Contact pushes on every surface node by itself. The force, the impulse and the duration of a contact settle as the mesh "
                    "is refined; the stress right at the contact does not, because neighbouring nodes carry unequal shares (a ball on a rigid "
                    "plane: 3, 7 and 17 % below Hertz at the first point of contact on three finer and finer meshes). For the stress at a "
                    f"contact set {CONTACT_PREFIX}scheme to 'points': within 1.4 % there, at a higher cost per step.", "engine"))
    else:
        out.append(("Contact acts at 12 points inside every surface triangle. A sharp corner goes in by about a tenth of an element edge "
                    "before a point feels it, and a node at the border of a contact can lie behind the surface by as much.", "engine"))
    if pairs or general is not None:
        what, overlap, part = (("node", " between their nodes", "a quarter") if _at_nodes(outcome)
                               else ("contact point (there are several in every surface triangle)", "", "0.15"))
        out.append((f"Contact between parts is found where a {what} of one surface goes behind a face of the other. Two edges that cross{overlap} "
                    f"are not felt until a {what.split(' (')[0]} arrives: they can overlap by up to about {part} of an element edge "
                    "without any force, so sharp edges that meet need small elements there.", "engine"))
    if general is not None and _at_nodes(outcome) and len(np.unique(mesh_bodies)) > 1:
        out.append(("In general contact the nodes on an edge that lies flush with an edge of another part (two boxes of the same outline, "
                    "stacked) carry nothing; the nodes inside the touching faces carry the load, and the joint is softer than it is. Contact "
                    "pairs of the touching faces in study.contacts do not have this limit; general contact can stay on beside them and "
                    "still holds those faces against every other part.", "engine"))
    if report.get("faceting_count"):
        out.append((f"{report['faceting_count']} {_places(report.get('scheme'))} of closely fitting curved faces started inside the flat facets of the other face, by up "
                    f"to {report.get('faceting_max', 0.0):.3g} m: that is the difference between the mesh and the round shape, taken as touching "
                    "without force.", "engine"))
    friction = largest_friction(study, options)
    if friction > 0.0:
        out.append(("Friction follows Coulomb's law with one constant coefficient for sticking and sliding; sticking is a stiff "
                    "spring, so a stuck surface creeps by a small elastic slip.", "engine"))
    smooth = [f"on rigid wall '{wall['name']}'" for wall in walls if wall["friction"] == 0.0]
    smooth += ["in general contact"] if general is not None and general["friction"] == 0.0 else []
    if smooth:
        out.append((f"Contact {' and '.join(smooth)} is frictionless, because no friction coefficient above 0 was given (the default is 0): parts "
                    "slide there without resistance.", "default"))
    if friction >= CHATTER_FRICTION:
        out.append((f"With a friction coefficient as high as {friction:g} an elastic body without damping can shake itself while it slides. "
                    "While it slides slower than it shakes, it feels less friction than coefficient times normal force and goes further than a "
                    "rigid body (10 to 15 % for a soft block starting from rest at 0.5, 1 to 2 % at 0.3). Fast sliding is hardly affected.", "engine"))
    for wall in walls:
        moving = f", moving at ({', '.join(f'{x:g}' for x in wall['velocity'])}) m/s" if any(wall["velocity"]) else ""
        on = "every surface node" if wall["faces"] is None else f"the nodes of faces {wall['faces']}"
        out.append((f"Rigid wall '{wall['name']}' through ({', '.join(f'{x:g}' for x in wall['point'])}) m with normal "
                    f"({', '.join(f'{x:.4g}' for x in wall['normal'])}), friction coefficient {wall['friction']:g}{moving}: it does not "
                    f"deform, has no mass, is infinite, and acts on {on} ({given_as(study, 'rigid_walls', WALLS_KEY)}).", "owner"))
    choice = report.get("initial_penetration")
    if report.get("initial_penetration_count") and choice in ("offset", "allow"):
        what = "taken as the starting position without force" if choice == "offset" else "pushed apart from the first step"
        out.append((f"{report['initial_penetration_count']} {_places(report.get('scheme'))} started inside another surface or behind a wall (deepest "
                    f"{report.get('initial_penetration_max', 0.0):.3g} m): {what} "
                    f"(solver.extra['{CONTACT_PREFIX}initial_penetration'] = '{choice}').", "owner"))
    return out
