"""Turn face and body selectors into ids, describe faces in plain words, and check names against rules.

Everything works from the ``GeometryModel`` data except ``FacesNearest``, which measures exact distances on
the cached shape, and ``FacesByExtreme`` in the rare case that a slightly tilted face competes along a slanted
direction. An empty or ambiguous selection raises ``SelectionError``: an ambiguous rule is an error, never a
guess, and so is one that cannot be decided without the shape. OCP is only imported inside functions.
"""

from __future__ import annotations

import difflib
import logging
import math
import threading
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

from pydantic import TypeAdapter, ValidationError

from fea.core.errors import InputError, SelectionError
from fea.core.geometry import (
    BodiesAll,
    BodiesById,
    BodiesByName,
    BodySelector,
    FaceInfo,
    FacesByCylinder,
    FacesByExtreme,
    FacesById,
    FacesByName,
    FacesByPlane,
    FaceSelector,
    FacesInBox,
    FacesNearest,
    GateCheck,
    GeometryModel,
)
from fea.core.results import Check
from fea.geometry.inspect import canonical_axis, face_signature, signature_mismatch

log = logging.getLogger(__name__)

#: A cylinder's axis matches the requested axis within this angle (either sense).
AXIS_ANGLE_TOL_DEG = 0.5
#: A planar face counts as facing the ``extreme`` direction when its outward normal is within this angle.
EXTREME_ANGLE_TOL_DEG = 0.5
#: The angle tolerance of a ``plane`` rule stays below this: at 90 degrees every planar face that does not look away
#: counts as facing the normal, and at 180 every planar face of the part.
MAX_PLANE_ANGLE_TOL_DEG = 90.0
#: ``nearest`` is ambiguous when the runner-up is within max(this, NEAREST_REL_TOL x nearest distance), in m.
NEAREST_ABS_TOL = 1e-6
NEAREST_REL_TOL = 0.01
#: Slack for the ``box`` test, relative to the model's bounding-box diagonal (floating-point noise only).
BOX_REL_SLACK = 1e-9
#: Margin around a face's bounding box when ``suggest_selectors`` proposes a box, relative to the diagonal.
SUGGEST_BOX_MARGIN_REL = 1e-6
#: A loaded shape matches the model when its bounding box agrees within this fraction of the diagonal.
SHAPE_MATCH_REL_TOL = 1e-3
#: ... and every face, id by id, has the model's area, centroid and box within this fraction of the diagonal.
FACE_MATCH_REL_TOL = 1e-6
#: Two values of a direction's components closer than this are the same direction.
SAME_DIRECTION_TOL = 1e-9
#: A plane this close to running along the requested normal (sine of the angle) has no offset along it.
PLANE_ALONG_NORMAL_SIN = 1e-9
#: A cylindrical face is a plain arc when its area and its centroid give the same angle within this fraction.
ARC_REL_TOL = 1e-3
#: Faces listed as "closest" when a selector matches nothing.
N_CLOSEST = 3
#: Name of the check returned by ``cross_check``.
CROSS_CHECK_NAME = "face_selection_cross_check"
#: Check of an import that says a face name stands for other faces than in the file, because of a repair. Its ``details``
#: hold ``{"names": {name: {"what", "faces_before", "faces_after"}}}``; such a name picks nothing until it is chosen anew.
NAMES_CHANGED_CODE = "face_names_changed"
#: Check of an import that holds one face name against the rule given for it (one check for each name).
NAME_RULE_CODE = "face_name_rule"

_FACE_ADAPTER: TypeAdapter[Any] = TypeAdapter(FaceSelector)
_BODY_ADAPTER: TypeAdapter[Any] = TypeAdapter(BodySelector)
_FACE_TYPES = (FacesById, FacesByName, FacesByPlane, FacesByExtreme, FacesByCylinder, FacesInBox, FacesNearest)
#: Selectors that follow the shape, so they can vouch for a name.
_GEOMETRIC_TYPES = (FacesByPlane, FacesByExtreme, FacesByCylinder, FacesInBox, FacesNearest)
_BODY_TYPES = (BodiesAll, BodiesById, BodiesByName)
_AXES = {"X": (1.0, 0.0, 0.0), "Y": (0.0, 1.0, 0.0), "Z": (0.0, 0.0, 1.0)}
_GEOM_HINT = "call describe_faces to see every face, or suggest_selectors(face_id) for rules that pick one face"
#: Error code, and what to do, when a rule can only be settled on the CAD shape and the caller said not to load it.
NEEDS_SHAPE_CODE = "needs_cad_shape"
NEEDS_SHAPE_HINT = "use the command geometry.highlight: it measures on the CAD shape, takes the same rule, returns the faces it picks and shows them"

Vec = tuple[float, float, float]


# ----------------------------------------------------------------- small helpers
def _dot(a: Sequence[float], b: Sequence[float]) -> float:
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


def _sub(a: Sequence[float], b: Sequence[float]) -> Vec:
    return (a[0] - b[0], a[1] - b[1], a[2] - b[2])


def _norm(a: Sequence[float]) -> float:
    return math.sqrt(_dot(a, a))


def _angle_deg(a: Vec, b: Vec) -> float:
    return math.degrees(math.acos(max(-1.0, min(1.0, _dot(a, b)))))


def _unit(v: Sequence[float], what: str, sel: Any) -> Vec:
    n = _norm(v)
    if not (math.isfinite(n) and n > 0):
        raise SelectionError(f"the {what} {tuple(v)} has no direction", hint="give a non-zero vector", details={"selector": _dump(sel)})
    return (v[0] / n, v[1] / n, v[2] / n)


def _diag(model: GeometryModel) -> float:
    b = model.bbox
    return max(_norm(_sub(b[3:], b[:3])), 1e-300)


def _bbox_distance(p: Sequence[float], bbox: Sequence[float]) -> float:
    d = [max(bbox[i] - p[i], 0.0, p[i] - bbox[i + 3]) for i in range(3)]
    return _norm(d)


def _dump(sel: Any) -> Any:
    return sel.model_dump(mode="json") if hasattr(sel, "model_dump") else repr(sel)[:500]


def _face_selector(selector: Any) -> Any:
    if isinstance(selector, _FACE_TYPES):
        return selector
    try:
        return _FACE_ADAPTER.validate_python(selector)
    except ValidationError as exc:
        raise SelectionError(
            f"not a face selector: {exc.errors()[0]['msg']}",
            hint="use by: id, name, plane, extreme, cylinder, box or nearest",
            details={"selector": repr(selector)[:500]},
        ) from exc


def _body_selector(selector: Any) -> Any:
    if isinstance(selector, _BODY_TYPES):
        return selector
    try:
        return _BODY_ADAPTER.validate_python(selector)
    except ValidationError as exc:
        raise SelectionError(
            f"not a body selector: {exc.errors()[0]['msg']}",
            hint="use by: all, id or name",
            details={"selector": repr(selector)[:500]},
        ) from exc


class _Fmt:
    """Lengths in the model's own unit, for messages and descriptions."""

    def __init__(self, model: GeometryModel):
        self.k = 1.0 / model.unit_scale_to_m
        self.unit = model.length_unit or "m"
        self.tiny = 1e-9 * _diag(model) * self.k

    def num(self, x_m: float) -> str:
        v = x_m * self.k
        if abs(v) < self.tiny:
            v = 0.0
        text = f"{v:.5g}"
        return "0" if text in ("-0", "0") else text

    def len(self, x_m: float) -> str:
        return f"{self.num(x_m)} {self.unit}"

    def pt(self, p: Sequence[float]) -> str:
        return f"({', '.join(self.num(c) for c in p)}) {self.unit}"

    def area(self, a_m2: float) -> str:
        return f"{a_m2 * self.k * self.k:.5g} {self.unit}^2"


def _axis_label(d: Sequence[float] | None) -> str | None:
    """'+Z' style label for a unit vector along a coordinate axis, else None."""
    if d is None:
        return None
    for name, e in _AXES.items():
        c = _dot(d, e)
        if abs(abs(c) - 1.0) < 1e-9:
            return ("+" if c > 0 else "-") + name
    return None


def _dir_text(d: Sequence[float]) -> str:
    return _axis_label(d) or "(" + ", ".join(f"{c:.4g}" for c in d) + ")"


def _axis_text(d: Sequence[float] | None) -> str:
    if d is None:
        return "unknown"
    lab = _axis_label(d)
    return lab[1] if lab else "(" + ", ".join(f"{c:.4g}" for c in canonical_axis(tuple(d))) + ")"


def _nothing(sel: Any, misses: list[tuple[Any, int, str]], what: str, hint: str = _GEOM_HINT) -> SelectionError:
    misses.sort(key=lambda m: m[0])
    closest = [{"id": fid, "why": why} for _, fid, why in misses[:N_CLOSEST]]
    msg = what
    if closest:
        msg += ". Closest: " + "; ".join(f"face {c['id']} {c['why']}" for c in closest)
    return SelectionError(msg, hint=hint, details={"selector": _dump(sel), "closest": closest})


# ----------------------------------------------------------------- face selectors
def _by_id(model: GeometryModel, sel: FacesById) -> list[int]:
    n = len(model.faces)
    if not sel.ids:
        raise SelectionError("the id selector lists no faces", hint=_GEOM_HINT, details={"selector": _dump(sel)})
    bad = sorted({i for i in sel.ids if not 1 <= i <= n})
    if bad:
        raise SelectionError(
            f"face ids {bad} do not exist; this model has faces 1..{n}",
            hint="ids change when the geometry changes; prefer a geometric rule",
            details={"selector": _dump(sel), "unknown_ids": bad, "n_faces": n},
        )
    return sorted(set(sel.ids))


def _bodies_for_ref(model: GeometryModel, ref: str) -> list[int]:
    """Bodies meant by the part after '@': the body with that id, or those with that name (both, if they differ)."""
    ids = {b.id for b in model.bodies if b.name == ref}
    if ref.isascii() and ref.isdigit() and 1 <= int(ref) <= len(model.bodies):
        ids.add(int(ref))
    return sorted(ids)


def _readings(model: GeometryModel, name: str) -> dict[tuple[int, ...], str]:
    """The sets of faces a name can mean, each with how it was read: as written, or as face name @ body."""
    out: dict[tuple[int, ...], str] = {}
    literal = tuple(f.id for f in model.faces if f.name == name)
    if literal:
        out[literal] = f"the face name '{name}' itself"
    for k in (i for i, c in enumerate(name) if c == "@"):
        face_name, ref = name[:k], name[k + 1 :]
        for body in _bodies_for_ref(model, ref):
            ids = tuple(f.id for f in model.faces if f.name == face_name and f.body == body)
            if ids:
                out.setdefault(ids, f"face name '{face_name}' on body {body}")
    return out


def _qualified_names(model: GeometryModel, face: FaceInfo) -> list[str]:
    """'name@body' forms that pick the faces of this name on this body and nothing else, body name first."""
    want = tuple(f.id for f in model.faces if f.name == face.name and f.body == face.body)
    if not 1 <= face.body <= len(model.bodies):
        return []
    refs = [model.body(face.body).name, str(face.body)]
    return [q for q in (f"{face.name}@{ref}" for ref in refs if ref) if list(_readings(model, q)) == [want]]


def _refuse_changed_name(model: GeometryModel, name: str, sel: Any) -> None:
    """Stop at a name that a repair at the import took off its face or spread over another one."""
    changed = next((c.details.get("names") or {} for c in model.gate.checks if c.code == NAMES_CHANGED_CODE and c.details), {})
    # 'name@body' speaks of the same name, unless a face really carries the whole text
    for known in (name, *(name[:k] for k, c in enumerate(name) if c == "@" and not any(f.name == name for f in model.faces))):
        if known in changed:
            now = changed[known].get("faces_after") or []
            raise SelectionError(
                f"the face name '{known}' no longer stands for the face it has in the STEP file: the repair at the import changed it "
                f"({changed[known].get('what')}); it is now on " + (f"faces {now}" if now else "no face"),
                code="face_name_changed",
                hint="look at the part and select the face by a geometric rule or by its id; " + _GEOM_HINT,
                details={"selector": _dump(sel), "name": known, **changed[known]},
            )


def _faces_named(model: GeometryModel, name: str, sel: Any) -> list[int]:
    _refuse_changed_name(model, name, sel)
    readings = _readings(model, name)
    if not readings:
        names = sorted({f.name for f in model.faces if f.name})
        if not names:
            raise SelectionError(
                f"no face is named '{name}': this model carries no face names (default STEP exports drop them)",
                hint="select by a geometric rule instead; " + _GEOM_HINT,
                details={"selector": _dump(sel), "name": name},
            )
        close = difflib.get_close_matches(name, names, n=5, cutoff=0.5)
        close += [n for n in names if n.lower() == name.lower() and n not in close]
        raise SelectionError(
            f"no face is named '{name}'" + (f"; did you mean {close}?" if close else ""),
            hint="names match exactly (case and spaces count); a name is never matched loosely",
            details={"selector": _dump(sel), "name": name, "similar": close, "n_named_faces": len(names)},
        )
    if len(readings) > 1:
        listing = "; ".join(f"{how}: faces {list(ids)}" for ids, how in readings.items())
        raise SelectionError(
            f"the face name '{name}' is ambiguous, it can be read as {listing}",
            hint="select these faces by ids or by a geometric rule, or rename them in CAD",
            details={"selector": _dump(sel), "name": name, "faces": sorted({i for ids in readings for i in ids})},
        )
    ids = list(next(iter(readings)))
    bodies = sorted({model.face(i).body for i in ids})
    if len(bodies) > 1:
        examples = [q[0] for q in (_qualified_names(model, model.face(i)) for i in ids) if q]
        raise SelectionError(
            f"the face name '{name}' is ambiguous: it is on faces {ids} in bodies {bodies}",
            hint=(f"qualify it with a body name or id, e.g. '{examples[0]}', or select by ids" if examples else "select these faces by ids"),
            details={"selector": _dump(sel), "name": name, "faces": ids, "bodies": bodies},
        )
    return ids


def _by_name(model: GeometryModel, sel: FacesByName) -> list[int]:
    if not sel.names:
        raise SelectionError("the name selector lists no names", hint=_GEOM_HINT, details={"selector": _dump(sel)})
    out: set[int] = set()
    for name in sel.names:
        out.update(_faces_named(model, name, sel))
    return sorted(out)


def _hold_against_rule(model: GeometryModel, sel: FacesByName, ids: list[int], shape: Any, load_shape: bool) -> None:
    """Refuse a selection by name whose own rule picks other faces: the name may have moved after a design change."""
    try:
        picked = resolve_faces(model, sel.rule, shape=shape, load_shape=load_shape)
    except SelectionError as exc:
        if exc.code == NEEDS_SHAPE_CODE:
            raise
        raise SelectionError(f"the rule beside the face name(s) {sel.names} picks nothing definite: {exc.message}", code=NAME_RULE_CODE,
                             hint=exc.hint, details={"selector": _dump(sel), "by_name": ids}) from exc
    if picked != ids:
        raise SelectionError(
            f"the face name(s) {sel.names} pick faces {ids}, but the rule beside them picks {picked}; a name may have moved after a design change",
            code=NAME_RULE_CODE, hint="look at both with geometry.highlight, then correct the names or the rule",
            details={"selector": _dump(sel), "by_name": ids, "by_rule": picked},
        )


def _planes(model: GeometryModel) -> list[FaceInfo]:
    return [f for f in model.faces if f.surface_type == "plane" and f.normal is not None]


def _tolerance(sel: Any) -> float:
    """The length tolerance of a rule. A negative one is refused (NaN too): it turns the comparison round, so that
    ``extreme`` finds no face far enough and falls back to every face that looks along the direction."""
    if not sel.tolerance >= 0.0:
        raise SelectionError(f"the tolerance must not be negative, got {sel.tolerance} m",
                             hint="leave it out to use 1e-6 m", details={"selector": _dump(sel)})  # fmt: skip
    return sel.tolerance


def _by_plane(model: GeometryModel, sel: FacesByPlane, fmt: _Fmt) -> list[int]:
    n = _unit(sel.normal, "plane normal", sel)
    if not 0.0 <= sel.angle_tolerance_deg < MAX_PLANE_ANGLE_TOL_DEG:  # also refuses NaN
        raise SelectionError(
            f"the angle tolerance must be at least 0 and below {MAX_PLANE_ANGLE_TOL_DEG:g} degrees, got {sel.angle_tolerance_deg}: "
            f"at {MAX_PLANE_ANGLE_TOL_DEG:g} and above every planar face would count as facing the normal",
            hint="leave it out to use 0.5 degrees", details={"selector": _dump(sel)},
        )  # fmt: skip
    cos_tol = math.cos(math.radians(sel.angle_tolerance_deg))
    tolerance = _tolerance(sel)
    hits: list[int] = []
    misses: list[tuple[Any, int, str]] = []
    for f in _planes(model):
        along = _dot(f.normal, n)
        if along >= cos_tol:
            # where the face's plane crosses the line through the origin along the requested normal
            off = _dot(f.normal, f.centroid) / along if abs(along) > PLANE_ALONG_NORMAL_SIN else math.inf
            if sel.offset is None or abs(off - sel.offset) <= tolerance:
                hits.append(f.id)
            elif math.isinf(off):
                misses.append(((0, off), f.id, f"faces {_dir_text(f.normal)} and has no offset along the requested normal"))
            else:
                misses.append(
                    ((0, abs(off - sel.offset)), f.id,
                     f"faces {_dir_text(f.normal)} as asked but lies at offset {fmt.len(off)}, not "
                     f"{fmt.len(sel.offset)} (off by {fmt.len(abs(off - sel.offset))})")
                )
        else:
            ang = _angle_deg(f.normal, n)
            misses.append(((1, ang), f.id, f"faces {_dir_text(f.normal)}, {ang:.3g} deg from the requested normal"))
    if hits:
        return sorted(hits)
    what = f"no planar face faces {_dir_text(n)}" + (f" at offset {fmt.len(sel.offset)}" if sel.offset is not None else "")
    if not misses:
        what += " (this model has no planar faces)"
    raise _nothing(sel, misses, what)


def _reach(f: FaceInfo, d: Vec) -> tuple[float, float]:
    """Bounds (low, high) on how far a planar face reaches along a direction; equal when the data settles it."""
    axis = next((i for i in range(3) if abs(d[i]) >= 1.0), None)  # within 1e-8 rad of a coordinate axis
    if axis is not None:
        value = f.bbox[axis + 3] if d[axis] > 0.0 else -f.bbox[axis]
        return value, value
    centre = _dot(d, f.centroid)
    along = _dot(d, f.normal)
    t = _sub(d, tuple(along * c for c in f.normal))  # the part of d that lies in the face's plane
    if _norm(t) <= SAME_DIRECTION_TOL:
        return centre, centre
    corner = sum(max(t[i] * (f.bbox[i] - f.centroid[i]), t[i] * (f.bbox[i + 3] - f.centroid[i])) for i in range(3))
    return centre, centre + max(0.0, corner)


def _exact_reach(face: Any, d: Vec, scale: float) -> float:
    """How far a face reaches along a direction (m), measured on the shape."""
    from OCP.BRepBuilderAPI import BRepBuilderAPI_Transform
    from OCP.gp import gp_Ax3, gp_Dir, gp_Pnt, gp_Trsf

    from fea.geometry.inspect import shape_bbox

    turn = gp_Trsf()
    turn.SetTransformation(gp_Ax3(gp_Pnt(0.0, 0.0, 0.0), gp_Dir(*d)))  # d becomes +Z
    return shape_bbox(BRepBuilderAPI_Transform(face, turn, True).Shape(), scale)[5]


def _extreme_ids(model: GeometryModel, d: Vec, tolerance: float, *, shape: Any = None, measure: bool = True) -> list[int] | None:
    """Planar faces that reach farthest along a direction; None when only the shape could tell and it is not at hand."""
    cos_tol = math.cos(math.radians(EXTREME_ANGLE_TOL_DEG))
    reach = {f.id: _reach(f, d) for f in _planes(model) if _dot(f.normal, d) >= cos_tol}
    if not reach:
        return []

    def split() -> tuple[list[int], list[int]]:
        top_low, top_high = (max(r[k] for r in reach.values()) for k in (0, 1))
        sure = [i for i, (low, _) in reach.items() if low >= top_high - tolerance]
        return sure, [i for i, (_, high) in reach.items() if high >= top_low - tolerance and i not in sure]

    sure, open_ = split()
    if open_ and len(reach) > 1:
        loaded = _shape_faces(model, shape) if measure else None
        if loaded is None:
            return None
        for i in [i for i, (low, high) in reach.items() if high > low]:
            exact = _exact_reach(loaded[0][i - 1], d, loaded[1])
            reach[i] = (exact, exact)
        sure, _ = split()
    return sorted(sure or reach)  # a single candidate needs no measurement


def _needs_shape(sel: Any, what: str) -> SelectionError:
    return SelectionError(f"{what} can only be told on the CAD shape, which is not loaded here", code=NEEDS_SHAPE_CODE,
                          hint=NEEDS_SHAPE_HINT, details={"selector": _dump(sel)})  # fmt: skip


def _by_extreme(model: GeometryModel, sel: FacesByExtreme, shape: Any = None, load_shape: bool = True) -> list[int]:
    d = _unit(sel.direction, "direction", sel)
    may_measure = load_shape or shape is not None
    ids = _extreme_ids(model, d, _tolerance(sel), shape=shape, measure=may_measure)
    if ids is None and not may_measure:
        raise _needs_shape(sel, f"which of several faces tilted slightly against each other reaches farthest along {_dir_text(d)}")
    if ids is None:
        raise SelectionError(
            f"which face reaches farthest along {_dir_text(d)} cannot be told without the part's exact shape, which could not be loaded: "
            "a face tilted slightly against that direction competes",
            hint="import the STEP file again, or use another rule; " + _GEOM_HINT, details={"selector": _dump(sel)},
        )  # fmt: skip
    if ids:
        return ids
    misses = [((_angle_deg(f.normal, d),), f.id, f"faces {_dir_text(f.normal)}, {_angle_deg(f.normal, d):.3g} deg away")
              for f in _planes(model)]
    raise _nothing(sel, misses, f"no planar face faces {_dir_text(d)} (within {EXTREME_ANGLE_TOL_DEG} deg)")


def _by_cylinder(model: GeometryModel, sel: FacesByCylinder, fmt: _Fmt) -> list[int]:
    if sel.radius is not None and sel.radius <= 0:
        raise SelectionError(f"cylinder radius must be positive, got {sel.radius} m", details={"selector": _dump(sel)})
    axis = _unit(sel.axis, "cylinder axis", sel) if sel.axis is not None else None
    cos_tol = math.cos(math.radians(AXIS_ANGLE_TOL_DEG))
    tolerance = _tolerance(sel)
    hits: list[int] = []
    misses: list[tuple[Any, int, str]] = []
    for f in model.faces:
        if f.surface_type != "cylinder" or f.radius is None:
            continue
        why: list[str] = []
        if sel.radius is not None and abs(f.radius - sel.radius) > tolerance:
            why.append(f"has radius {fmt.len(f.radius)} (diameter {fmt.len(2 * f.radius)}), not {fmt.len(sel.radius)}")
        if axis is not None and (f.axis_direction is None or abs(_dot(f.axis_direction, axis)) < cos_tol):
            why.append(f"has axis {_axis_text(f.axis_direction)}, not {_axis_text(axis)}")
        if sel.holes_only and not f.is_hole:
            why.append("is not a hole (material inside it, or it does not wrap all the way round)")
        if not why:
            hits.append(f.id)
        else:
            rel = abs(f.radius - sel.radius) / sel.radius if sel.radius else 0.0
            misses.append(((len(why), rel), f.id, "; ".join(why)))
    if hits:
        return sorted(hits)
    parts = [f"radius {fmt.len(sel.radius)}" if sel.radius is not None else "",
             f"axis {_axis_text(axis)}" if axis is not None else "", "holes only" if sel.holes_only else ""]
    what = ("no cylindrical face matches " + ", ".join(p for p in parts if p)) if any(parts) else "no cylindrical face"
    if not misses:
        what += " (this model has no cylindrical faces)"
    raise _nothing(sel, misses, what)


def _by_box(model: GeometryModel, sel: FacesInBox, fmt: _Fmt) -> list[int]:
    lo, hi = sel.min, sel.max
    if any(lo[i] > hi[i] for i in range(3)):
        raise SelectionError(f"box min {lo} is not below max {hi} on every axis", details={"selector": _dump(sel)})
    slack = BOX_REL_SLACK * _diag(model)
    hits: list[int] = []
    misses: list[tuple[Any, int, str]] = []
    sides = ("-x", "-y", "-z", "+x", "+y", "+z")
    for f in model.faces:
        out = [lo[i] - f.bbox[i] for i in range(3)] + [f.bbox[i + 3] - hi[i] for i in range(3)]
        worst = max(range(6), key=lambda k: out[k])
        if out[worst] <= slack:
            hits.append(f.id)
        else:
            misses.append(((out[worst],), f.id, f"sticks out {fmt.len(out[worst])} beyond the box on {sides[worst]}"))
    if hits:
        return sorted(hits)
    raise _nothing(sel, misses, f"no face lies inside the box {fmt.pt(lo)} to {fmt.pt(hi)}")


# ----------------------------------------------------------------- nearest: exact on the shape
_SHAPES: dict[tuple[str, str, str, int], tuple[list[Any], float]] = {}
_SHAPES_MAX = 8
_SHAPES_LOCK = threading.Lock()  # guards _SHAPES; shapes are loaded outside it


def _load_model_shape(model: GeometryModel) -> Any | None:
    """The model's cached shape via ``fea.geometry.store.load_shape``, else read from ``brep_path``, else None."""
    from fea.geometry.store import load_shape

    try:
        return load_shape(model)
    except Exception as exc:
        log.warning("load_shape failed for model %s (%s); reading the .brep directly", model.id, exc)
    path = Path(model.brep_path) if model.brep_path else None
    if path is None or not path.is_file():
        return None
    from OCP.BRep import BRep_Builder
    from OCP.BRepTools import BRepTools
    from OCP.TopoDS import TopoDS_Shape

    shape = TopoDS_Shape()
    if not BRepTools.Read_s(shape, str(path), BRep_Builder()) or shape.IsNull():
        log.warning("could not read the cached shape %s", path)
        return None
    return shape


def _prepare(model: GeometryModel, shape: Any) -> tuple[list[Any], float] | None:
    """The shape's faces in id order and its length scale to m, if it really is this model's shape.

    The box of the whole part settles the unit; then every face must have the area, centroid and box the
    model states for its id, so a shape with the same faces in another order is not used.
    """
    from fea.geometry.inspect import faces_in_order, measured_signature, shape_bbox

    faces = faces_in_order(shape)
    if len(faces) != len(model.faces):
        log.warning("the loaded shape has %d faces but model %s has %d; not using it", len(faces), model.id, len(model.faces))
        return None
    raw = shape_bbox(shape, 1.0)
    tol = SHAPE_MATCH_REL_TOL * _diag(model)
    for scale in (model.unit_scale_to_m, 1.0):
        if max(abs(raw[i] * scale - model.bbox[i]) for i in range(6)) > tol:
            continue
        for info, face in zip(model.faces, faces, strict=True):
            if signature_mismatch(face_signature(info), measured_signature(face, scale), _diag(model)) > FACE_MATCH_REL_TOL:
                log.warning("face %d of the loaded shape is not face %d of model %s; not using the shape", info.id, info.id, model.id)
                return None
        return faces, scale
    log.warning("the loaded shape's bounding box does not match model %s; not using it", model.id)
    return None


def _shape_faces(model: GeometryModel, shape: Any | None) -> tuple[list[Any], float] | None:
    if shape is not None:
        return _prepare(model, shape)
    key = (model.id, model.brep_path, model.source_sha256, len(model.faces))
    with _SHAPES_LOCK:
        if key in _SHAPES:
            return _SHAPES[key]
    loaded = _load_model_shape(model)
    prepared = _prepare(model, loaded) if loaded is not None else None
    if prepared is not None:
        with _SHAPES_LOCK:
            if key in _SHAPES:  # another thread was faster
                return _SHAPES[key]
            while len(_SHAPES) >= _SHAPES_MAX:
                _SHAPES.pop(next(iter(_SHAPES)))
            _SHAPES[key] = prepared
    return prepared


def _exact_distance(p: Sequence[float], face: Any, scale: float) -> float:
    from OCP.BRepBuilderAPI import BRepBuilderAPI_MakeVertex
    from OCP.BRepExtrema import BRepExtrema_DistShapeShape
    from OCP.gp import gp_Pnt

    vertex = BRepBuilderAPI_MakeVertex(gp_Pnt(p[0] / scale, p[1] / scale, p[2] / scale)).Vertex()
    dss = BRepExtrema_DistShapeShape(vertex, face)
    if not dss.IsDone():
        raise SelectionError("exact point-to-face distance failed in OpenCascade", details={"point": list(p)})
    return dss.Value() * scale


def _surface_distance(p: Sequence[float], f: FaceInfo) -> float:
    """Distance to the face's underlying surface (a lower bound on the distance to the face)."""
    if f.surface_type == "plane" and f.normal is not None:
        return abs(_dot(f.normal, _sub(p, f.centroid)))
    if f.surface_type in ("cylinder", "sphere") and f.axis_origin is not None and f.radius is not None:
        rel = _sub(p, f.axis_origin)
        if f.surface_type == "cylinder" and f.axis_direction is not None:
            t = _dot(rel, f.axis_direction)
            rel = _sub(rel, tuple(t * c for c in f.axis_direction))
        return abs(_norm(rel) - f.radius)
    return 0.0


def _farthest_possible(p: Sequence[float], bbox: Sequence[float]) -> float:
    """An upper bound on the distance to a face: it touches every side of its bounding box somewhere."""
    far = [max(abs(p[i] - bbox[i]), abs(p[i] - bbox[i + 3])) for i in range(3)]
    sides = [(i, bbox[i + k]) for i in range(3) for k in (0, 3)]
    return min(_norm([p[i] - at if j == i else far[j] for j in range(3)]) for i, at in sides)


def _tie_margin(d1: float) -> float:
    return max(NEAREST_ABS_TOL, NEAREST_REL_TOL * d1)


def face_distances(
    model: GeometryModel, point: Sequence[float], *, shape: Any = None, load_shape: bool = True
) -> tuple[list[tuple[float, int]], bool]:
    """Sorted (distance in m, face id) for the faces that can decide ``nearest``, and whether they are exact.

    Exact distances come from OpenCascade on the cached shape (faces that cannot be nearest are pruned by
    their bounding boxes). Without the shape, each distance is estimated as the larger of the distance to
    the face's bounding box and to its underlying surface: a lower bound, too small over holes and cut-outs.
    The ``nearest`` selector does not choose by estimates. ``load_shape=False`` never loads the shape: the
    distances are estimates then, unless ``shape`` is given.
    """
    lower = sorted((_bbox_distance(point, f.bbox), f.id) for f in model.faces)
    loaded = _shape_faces(model, shape) if load_shape or shape is not None else None
    if loaded is None:
        if load_shape:
            log.warning(
                "distances to the faces of model %s are only estimated (the shape could not be loaded): each is a lower bound, "
                "too small over a hole or cut-out", model.id,
            )
        est = sorted((max(lb, _surface_distance(point, model.face(fid))), fid) for lb, fid in lower)
        return est, False
    faces, scale = loaded
    exact: list[tuple[float, int]] = []
    for lb, fid in lower:
        if len(exact) >= 2:
            exact.sort()
            if lb > exact[1][0] + _tie_margin(exact[0][0]):
                break
        exact.append((_exact_distance(point, faces[fid - 1], scale), fid))
    exact.sort()
    return exact, True


def _by_nearest(model: GeometryModel, sel: FacesNearest, fmt: _Fmt, shape: Any, load_shape: bool = True) -> list[int]:
    if not model.faces:
        raise SelectionError("the model has no faces", details={"selector": _dump(sel)})
    dists, exact = face_distances(model, sel.point, shape=shape, load_shape=load_shape)
    d1, id1 = dists[0]
    if sel.max_distance is not None and d1 > sel.max_distance:  # certain with lower bounds too
        how = "" if exact else "at least "
        misses = [((d,), fid, f"is {how}{fmt.len(d)} away") for d, fid in dists]
        raise _nothing(sel, misses, f"no face lies within {fmt.len(sel.max_distance)} of {fmt.pt(sel.point)}")
    if not exact:
        return [_nearest_from_bounds(model, sel, fmt, dists, not_loaded=not load_shape and shape is None)]
    tied = [(d, fid) for d, fid in dists if d - d1 <= _tie_margin(d1)]
    if len(tied) > 1:
        listing = "; ".join(f"face {fid} at {fmt.len(d)}" for d, fid in tied)
        raise SelectionError(
            f"the face nearest {fmt.pt(sel.point)} is ambiguous: {listing}",
            hint="move the point onto the face you mean, away from its edges, or use another rule; " + _GEOM_HINT,
            details={"selector": _dump(sel), "tied": [{"id": fid, "distance": d} for d, fid in tied], "exact": exact},
        )
    return [id1]


def _nearest_from_bounds(
    model: GeometryModel, sel: FacesNearest, fmt: _Fmt, lower: list[tuple[float, int]], *, not_loaded: bool = False
) -> int:
    """The nearest face when lower and upper bounds on the distances prove it; an error otherwise, never an estimate."""
    upper, winner = min((_farthest_possible(sel.point, f.bbox), f.id) for f in model.faces)
    rival = min((d for d, fid in lower if fid != winner), default=math.inf)
    if upper + _tie_margin(upper) < rival and (sel.max_distance is None or upper <= sel.max_distance):
        return winner
    if not_loaded:
        raise _needs_shape(sel, f"the face nearest {fmt.pt(sel.point)}")
    listing = "; ".join(f"face {fid} at {fmt.len(d)} or more" for d, fid in lower[:N_CLOSEST])
    raise SelectionError(
        f"the face nearest {fmt.pt(sel.point)} cannot be told without the part's exact shape, which could not be loaded or does not "
        f"match this model. Candidates: {listing}",
        hint="import the STEP file again to rebuild its shape, or use another rule; " + _GEOM_HINT,
        details={"selector": _dump(sel), "at_least": [{"id": fid, "distance": d} for d, fid in lower[:N_CLOSEST]], "exact": False},
    )


# ----------------------------------------------------------------- public API
def resolve_faces(
    model: GeometryModel, selector: Any, *, shape: Any = None, expect: int | None = None, load_shape: bool = True
) -> list[int]:
    """Sorted face ids picked by a face selector (a model or its dict); raises ``SelectionError`` if none or ambiguous.

    ``shape`` (the model's ``TopoDS_Shape``, in the file's unit or in metres) is only used by ``nearest`` and,
    for a tilted face along a slanted direction, by ``extreme``; without it the cached shape is loaded. A
    choice that needs the shape is an error when it cannot be loaded or does not match the model.
    ``load_shape=False`` never loads it, so OpenCascade is not imported (for the engine process): most rules are
    answered all the same, and one that needs the shape raises ``SelectionError`` with the code ``needs_cad_shape``.
    ``expect`` is the number of faces the rule must pick (e.g. 4 bolt holes), so a removed or added
    feature is an error rather than a silent change.
    """
    sel = _face_selector(selector)
    fmt = _Fmt(model)
    if isinstance(sel, FacesById):
        ids = _by_id(model, sel)
    elif isinstance(sel, FacesByName):
        ids = _by_name(model, sel)
        if sel.rule is not None:
            _hold_against_rule(model, sel, ids, shape, load_shape)
    elif isinstance(sel, FacesByPlane):
        ids = _by_plane(model, sel, fmt)
    elif isinstance(sel, FacesByExtreme):
        ids = _by_extreme(model, sel, shape, load_shape)
    elif isinstance(sel, FacesByCylinder):
        ids = _by_cylinder(model, sel, fmt)
    elif isinstance(sel, FacesInBox):
        ids = _by_box(model, sel, fmt)
    else:
        ids = _by_nearest(model, sel, fmt, shape, load_shape)
    if expect is not None and len(ids) != expect:
        raise SelectionError(
            f"the rule picked {len(ids)} face{'s' if len(ids) != 1 else ''} {ids}, but {expect} were expected",
            hint="the design may have gained or lost a feature; " + _GEOM_HINT,
            details={"selector": _dump(sel), "picked": ids, "expected": expect},
        )
    return ids


def resolve_bodies(model: GeometryModel, selector: Any) -> list[int]:
    """Sorted body ids picked by a body selector; raises ``SelectionError`` if none or ambiguous."""
    sel = _body_selector(selector)
    n = len(model.bodies)
    if isinstance(sel, BodiesAll):
        if not n:
            raise SelectionError("the model has no solid bodies", details={"selector": _dump(sel)})
        return [b.id for b in model.bodies]
    if isinstance(sel, BodiesById):
        bad = sorted({i for i in sel.ids if not 1 <= i <= n})
        if not sel.ids or bad:
            raise SelectionError(
                f"body ids {bad} do not exist; this model has bodies 1..{n}" if bad else "the id selector lists no bodies",
                details={"selector": _dump(sel), "unknown_ids": bad, "n_bodies": n},
            )
        return sorted(set(sel.ids))
    if not sel.names:
        raise SelectionError("the name selector lists no names", details={"selector": _dump(sel)})
    out: set[int] = set()
    for name in sel.names:
        ids = [b.id for b in model.bodies if b.name == name]
        if not ids:
            names = sorted({b.name for b in model.bodies if b.name})
            close = difflib.get_close_matches(name, names, n=5, cutoff=0.5)
            raise SelectionError(
                f"no body is named '{name}'" + (f"; did you mean {close}?" if close else "")
                + ("" if names else " (this model carries no body names)"),
                hint="names match exactly; select bodies by id otherwise",
                details={"selector": _dump(sel), "name": name, "similar": close},
            )
        if len(ids) > 1:
            raise SelectionError(
                f"the body name '{name}' is ambiguous: bodies {ids} all carry it",
                hint="select these bodies by id",
                details={"selector": _dump(sel), "name": name, "bodies": ids},
            )
        out.update(ids)
    return sorted(out)


def resolver_for(model: GeometryModel, *, shape: Any = None) -> tuple[Callable[[Any], list[int]], Callable[[Any], list[int]]]:
    """``(faces_fn, bodies_fn)`` bound to one model, ready for ``fea.core.study.resolve_study``."""

    def faces_fn(selector: Any) -> list[int]:
        return resolve_faces(model, selector, shape=shape)

    def bodies_fn(selector: Any) -> list[int]:
        return resolve_bodies(model, selector)

    return faces_fn, bodies_fn


def _describe(f: FaceInfo, fmt: _Fmt, extremes: dict[str, set[int]], multi_body: bool) -> str:
    t = f.surface_type
    if t == "plane" and f.normal is not None:
        lab = _axis_label(f.normal)
        if lab:
            i = "XYZ".index(lab[1])
            a, b = (k for k in range(3) if k != i)
            ea, eb = f.bbox[a + 3] - f.bbox[a], f.bbox[b + 3] - f.bbox[b]
            text = f"plane, normal {lab}, {fmt.num(ea)} x {fmt.num(eb)} {fmt.unit}, at {'xyz'[i]} = {fmt.len(f.centroid[i])}"
            if ea * eb > 0 and f.area < 0.99 * ea * eb:
                text += f" (area {fmt.area(f.area)}, {100.0 * f.area / (ea * eb):.2g} % of that bounding rectangle)"
            if f.id in extremes.get(lab, ()):
                text += f"; outermost face along {lab}"
        else:
            text = (f"plane, normal {_dir_text(f.normal)}, area {fmt.area(f.area)}, centroid {fmt.pt(f.centroid)}, "
                    f"offset {fmt.len(_dot(f.normal, f.centroid))} along its normal")
    elif t == "cylinder" and f.radius is not None and f.axis_direction is not None and f.axis_origin is not None:
        kind = "hole" if f.is_hole else "cylinder"
        text = (f"{kind}, radius {fmt.len(f.radius)} (diameter {fmt.len(2 * f.radius)}), "
                f"axis {_axis_text(f.axis_direction)} through {fmt.pt(f.axis_origin)}")
        lab = _axis_label(f.axis_direction)
        if lab:
            i = "XYZ".index(lab[1])
            length = f.bbox[i + 3] - f.bbox[i]
            text += f", length {fmt.len(length)}"
            if length > 0:
                arc = f.area / (f.radius * length)
                if arc < math.radians(359.0):
                    # a plain arc has its centroid at radius x sin(arc/2)/(arc/2); a wall with a slanted or notched end has not
                    offset = _norm(_sub(f.centroid, f.axis_origin)) / f.radius
                    if abs(offset - math.sin(arc / 2.0) / (arc / 2.0)) <= ARC_REL_TOL:
                        text += f", about {math.degrees(arc):.0f} deg of arc"
                    else:
                        text += f", its area is {100.0 * arc / (2.0 * math.pi):.0f} % of a full cylinder of that length"
    elif t == "cone" and f.axis_origin is not None and f.axis_direction is not None:
        text = f"cone, axis {_dir_text(f.axis_direction)} from apex {fmt.pt(f.axis_origin)}, area {fmt.area(f.area)}"
    elif t == "sphere" and f.radius is not None and f.axis_origin is not None:
        text = f"sphere, radius {fmt.len(f.radius)}, centre {fmt.pt(f.axis_origin)}, area {fmt.area(f.area)}"
    elif t == "torus" and f.radius is not None and f.axis_origin is not None and f.axis_direction is not None:
        text = (f"torus, major radius {fmt.len(f.radius)}, axis {_axis_text(f.axis_direction)}, "
                f"centre {fmt.pt(f.axis_origin)}, area {fmt.area(f.area)}")
    else:
        size = " x ".join(fmt.num(f.bbox[k + 3] - f.bbox[k]) for k in range(3))
        text = f"freeform ({t}) surface, area {fmt.area(f.area)}, centroid {fmt.pt(f.centroid)}, box {size} {fmt.unit}"
    if multi_body:
        text += f"; body {f.body}"
    return text


def _check_face_id(model: GeometryModel, fid: int) -> FaceInfo:
    if not isinstance(fid, int) or not 1 <= fid <= len(model.faces):
        raise SelectionError(f"face id {fid} does not exist; this model has faces 1..{len(model.faces)}",
                             details={"face_id": str(fid), "n_faces": len(model.faces)})
    return model.face(fid)


def describe_faces(model: GeometryModel, ids: Sequence[int] | None = None) -> list[dict[str, Any]]:
    """One short plain-language entry per face (e.g. 'plane, normal +Z, 40 x 20 mm, at z = 5 mm') to choose faces by."""
    faces = model.faces if ids is None else [_check_face_id(model, i) for i in ids]
    fmt = _Fmt(model)
    tol = 1e-9 * _diag(model)
    extremes = {f"{s}{k}": set(_extreme_ids(model, tuple(c * (1.0 if s == "+" else -1.0) for c in e), tol, measure=False) or ())
                for k, e in _AXES.items() for s in "+-"}
    multi = len(model.bodies) > 1
    out = []
    for f in faces:
        entry: dict[str, Any] = {"id": f.id}
        if f.name:
            entry["name"] = f.name
        entry |= {"body": f.body, "type": f.surface_type, "description": _describe(f, fmt, extremes, multi)}
        out.append(entry)
    return out


def _tidy(x: float) -> float:
    return round(x, 12) + 0.0


def _point_on_face(face: Any, scale: float) -> tuple[float, float, float] | None:
    """A point inside a face, far from its edges (m), found by sampling its parameter range."""
    from OCP.BRepAdaptor import BRepAdaptor_Surface
    from OCP.BRepBuilderAPI import BRepBuilderAPI_MakeVertex
    from OCP.BRepClass import BRepClass_FaceClassifier
    from OCP.BRepExtrema import BRepExtrema_DistShapeShape
    from OCP.BRepTools import BRepTools
    from OCP.gp import gp_Pnt2d
    from OCP.TopAbs import TopAbs_IN

    umin, umax, vmin, vmax = BRepTools.UVBounds_s(face)
    adaptor = BRepAdaptor_Surface(face, True)
    edges = _edges_compound(face)
    best: tuple[float, Any] | None = None
    n = 9
    for i in range(n):
        for j in range(n):
            u = umin + (umax - umin) * (i + 0.5) / n
            v = vmin + (vmax - vmin) * (j + 0.5) / n
            if BRepClass_FaceClassifier(face, gp_Pnt2d(u, v), 1e-9).State() != TopAbs_IN:
                continue
            p = adaptor.Value(u, v)
            dss = BRepExtrema_DistShapeShape(BRepBuilderAPI_MakeVertex(p).Vertex(), edges)
            d = dss.Value() if dss.IsDone() else 0.0
            if best is None or d > best[0]:
                best = (d, p)
    if best is None:
        return None
    p = best[1]
    return (p.X() * scale, p.Y() * scale, p.Z() * scale)


def _edges_compound(face: Any) -> Any:
    from OCP.BRep import BRep_Builder
    from OCP.TopAbs import TopAbs_EDGE
    from OCP.TopExp import TopExp_Explorer
    from OCP.TopoDS import TopoDS_Compound

    builder, comp = BRep_Builder(), TopoDS_Compound()
    builder.MakeCompound(comp)
    exp = TopExp_Explorer(face, TopAbs_EDGE)
    while exp.More():
        builder.Add(comp, exp.Current())
        exp.Next()
    return comp


def suggest_selectors(
    model: GeometryModel, face_id: int, *, include_name: bool = True, shape: Any = None, load_shape: bool = True
) -> list[Any]:
    """Selectors that pick exactly this face, most change-tolerant first, so a choice by id can become a rule.

    Each one is verified by resolving it. ``nearest`` is only proposed when exact distances are available.
    An empty list means none of the rules tried here isolates the face; another one still may (or select it by id).
    ``load_shape=False`` never loads the shape (see ``resolve_faces``) and leaves out the rules that need it.
    """
    f = _check_face_id(model, face_id)
    cands: list[Any] = []
    if include_name and f.name:
        cands += [FacesByName(names=[name]) for name in (f.name, *_qualified_names(model, f))]
    if f.surface_type == "plane" and f.normal is not None:
        n = tuple(_tidy(c) for c in f.normal)
        cands.append(FacesByExtreme(direction=n))
    if f.surface_type == "cylinder" and f.radius is not None:
        hole = bool(f.is_hole)
        cands.append(FacesByCylinder(radius=_tidy(f.radius), holes_only=hole))
        if f.axis_direction is not None:
            cands.append(FacesByCylinder(radius=_tidy(f.radius), axis=tuple(_tidy(c) for c in f.axis_direction), holes_only=hole))
    if f.surface_type == "plane" and f.normal is not None:
        n = tuple(_tidy(c) for c in f.normal)
        cands.append(FacesByPlane(normal=n))
        cands.append(FacesByPlane(normal=n, offset=_tidy(_dot(f.normal, f.centroid))))
    loaded = _shape_faces(model, shape) if load_shape or shape is not None else None
    if loaded is not None:
        point = _point_on_face(loaded[0][face_id - 1], loaded[1])
        if point is not None:
            cands.append(FacesNearest(point=tuple(_tidy(c) for c in point)))
    m = SUGGEST_BOX_MARGIN_REL * _diag(model)
    cands.append(FacesInBox(min=tuple(_tidy(c - m) for c in f.bbox[:3]), max=tuple(_tidy(c + m) for c in f.bbox[3:])))
    out: list[Any] = []
    for c in cands:
        try:
            if resolve_faces(model, c, shape=shape, load_shape=load_shape) == [face_id] and c not in out:
                out.append(c)
        except SelectionError:
            continue
    return out


def cross_check(model: GeometryModel, by_name_selector: Any, by_rule_selector: Any, *, shape: Any = None) -> Check:
    """Whether a name-based and a rule-based selection pick the same faces (decision D6's safeguard).

    It fails unless the first selector goes by name and the second by geometry: names compared with names or
    with ids chosen on the same import would agree without checking anything.
    """
    try:
        named, rule = _face_selector(by_name_selector), _face_selector(by_rule_selector)
    except SelectionError as exc:
        return Check(name=CROSS_CHECK_NAME, status="fail", message=f"nothing was compared: {exc.message}")
    if not isinstance(named, FacesByName) or not isinstance(rule, _GEOMETRIC_TYPES):
        message = f"nothing was compared: the check needs a selector by name and one by geometry, not by '{named.by}' and by '{rule.by}'"
        return Check(name=CROSS_CHECK_NAME, status="fail", message=message)
    picks: list[list[int]] = []
    for label, sel in (("name", named), ("rule", rule)):
        try:
            picks.append(resolve_faces(model, sel, shape=shape))
        except SelectionError as exc:
            return Check(name=CROSS_CHECK_NAME, status="fail", message=f"the {label}-based selection failed: {exc.message}")
    a, b = picks
    diff = set(a) ^ set(b)
    if not diff:
        return Check(name=CROSS_CHECK_NAME, status="pass", message=f"name and rule both pick faces {a}", value=0.0, limit=0.0)
    return Check(
        name=CROSS_CHECK_NAME,
        status="fail",
        message=(f"name picks faces {a} but the rule picks {b}: only by name {sorted(set(a) - set(b))}, "
                 f"only by rule {sorted(set(b) - set(a))}; a name may have moved after a design change"),
        value=float(len(diff)),
        limit=0.0,
    )


def name_rules(rules: Mapping[str, Any] | None) -> dict[str, Any]:
    """The rules that face names are held against, checked: each must go by geometry, or it could not vouch for a name."""
    out: dict[str, Any] = {}
    for name, rule in (rules or {}).items():
        if not isinstance(name, str) or not name.strip():
            raise InputError(f"a face rule needs the name of a face, got {name!r}", code="bad_face_rule", hint="give {'load_face': {'by': 'extreme', ...}}")
        try:
            sel = _face_selector(rule)
        except SelectionError as exc:
            raise InputError(f"the rule for the face name '{name}' cannot be read: {exc.message}", code="bad_face_rule", hint=exc.hint) from exc
        if not isinstance(sel, _GEOMETRIC_TYPES):
            raise InputError(f"the rule for the face name '{name}' goes by '{sel.by}', which cannot vouch for a name", code="bad_face_rule",
                             hint="use a rule by geometry: plane, extreme, cylinder, box or nearest")  # fmt: skip
        out[name] = sel
    return out


def check_name_rules(model: GeometryModel, rules: Mapping[str, Any], *, shape: Any = None) -> list[GateCheck]:
    """``cross_check`` of each face name against its rule, as blocking checks of the import that name the face."""
    out = []
    for name, rule in name_rules(rules).items():
        by_name = FacesByName(names=[name])
        found = cross_check(model, by_name, rule, shape=shape)
        ok = found.status == "pass"
        picks: list[set[int]] = []
        for sel in (by_name, rule):
            try:
                picks.append(set(resolve_faces(model, sel, shape=shape)))
            except SelectionError:
                picks.append(set())
        where = sorted(picks[0] ^ picks[1]) if not ok else sorted(picks[0])
        out.append(
            GateCheck(
                code=NAME_RULE_CODE, severity="fail", passed=ok, message=f"face name '{name}': {found.message}", where=where,
                value=found.value, limit=found.limit,
                details={"name": name, "rule": rule.model_dump(mode="json"), "by_name": sorted(picks[0]), "by_rule": sorted(picks[1])},
            )  # fmt: skip
        )
    return out
