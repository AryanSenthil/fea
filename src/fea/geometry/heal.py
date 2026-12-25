"""Explicit healing of an imported shape, with every change reported in plain words.

Healing never happens on import by itself: the gate reads the raw file, and ``heal_shape`` is the
separate, deliberate step. It works on a copy (the input shape is left untouched), runs sewing when
asked and OpenCascade's ShapeFix, then compares before and after to say what changed, on which
faces, and by how much. A change larger than ``HealOptions.allowed_deviation`` is marked
``within_tolerance = False``: it is an assumption that needs the owner's approval. So does a repair that
changes the volume by more than ``VOLUME_CHANGE_NEEDS_APPROVAL_REL``, even when no surface moved.

OCP 8.0.1 cannot return ShapeFix's own message texts, so the report is built from the comparison of
the shape before and after, which is independent of what ShapeFix says about itself. A face that
ShapeFix rebuilt without any measurable difference is no change of its own: when something else changed, the
result lists it under ``rewritten_faces``; when it is all that happened and it made an invalid shape valid, it is
the change ``rewrite_face``; when nothing measurable changed otherwise the input shape itself is returned.
"""

from __future__ import annotations

import logging
import math
from collections import Counter
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from typing import Any, Literal

from OCP.BRep import BRep_Builder, BRep_Tool
from OCP.BRepAdaptor import BRepAdaptor_Curve, BRepAdaptor_Surface
from OCP.BRepBuilderAPI import BRepBuilderAPI_Copy, BRepBuilderAPI_MakeVertex, BRepBuilderAPI_Sewing
from OCP.BRepCheck import BRepCheck_Analyzer
from OCP.BRepClass import BRepClass_FaceClassifier
from OCP.BRepExtrema import BRepExtrema_DistShapeShape
from OCP.BRepGProp import BRepGProp
from OCP.BRepTools import BRepTools
from OCP.collections import IndexedMap_TopoDS_Shape_TopTools_ShapeMapHasher as ShapeMap
from OCP.GeomAPI import GeomAPI_ProjectPointOnSurf
from OCP.gp import gp_Pnt, gp_Pnt2d
from OCP.GProp import GProp_GProps
from OCP.ShapeFix import ShapeFix_Shape, ShapeFix_Solid
from OCP.TopAbs import (
    TopAbs_COMPOUND,
    TopAbs_EDGE,
    TopAbs_FACE,
    TopAbs_IN,
    TopAbs_SHELL,
    TopAbs_SOLID,
    TopAbs_VERTEX,
    TopAbs_WIRE,
)
from OCP.TopExp import TopExp
from OCP.TopoDS import TopoDS, TopoDS_Compound, TopoDS_Iterator, TopoDS_Shape
from pydantic import BaseModel, ConfigDict

from fea.core.geometry import HealingRecord
from fea.core.units import Length
from fea.geometry.gate import area_of, edge_use_counts, items, length_of, length_text, volume_of
from fea.geometry.importer import outline_edges, shape_map

log = logging.getLogger(__name__)

Numbering = Literal["healed", "input"]

#: A measured distance may exceed the allowed deviation by this fraction (rounding) and still count as within it.
TOLERANCE_SLACK_REL = 1e-6
#: Two faces are the same geometry when area, boundary length and centroid agree to this fraction.
SAME_GEOMETRY_REL_TOL = 1e-9
#: A repair that changes the volume of the part, or of one of its bodies, by more than this fraction always waits for the
#: owner's approval, however little the surfaces moved. Turning a face or a boundary the wrong way round moves nothing and
#: still makes another part: 12 damaged test files passed the check after such repairs with up to five times their volume.
#: Volumes are compared with their sign, so a body that is turned inside out counts as changed. Decided on 2026-12-23.
VOLUME_CHANGE_NEEDS_APPROVAL_REL = 0.01


class HealOptions(BaseModel):
    """What healing may do and how large a change it may make. Lengths are metres."""

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    unit_scale_to_m: float = 1e-3  # the size of one shape unit in metres (the file's length unit)
    allowed_deviation: Length = 1e-6  # a larger geometric change needs the owner's approval
    approved_beyond_tolerance: bool = False  # the owner has approved changes above allowed_deviation
    fix_shape: bool = True  # run ShapeFix_Shape
    sew: bool = False  # sew faces first when the shape has free edges
    sew_tolerance: Length = 1e-5  # gaps up to this are closed by sewing
    make_solids: bool = True  # turn closed shells that are not solids into solids
    precision: Length = 1e-10  # ShapeFix working precision
    max_tolerance: Length = 1e-3  # ShapeFix may not raise a tolerance above this
    even_if_gate_passes: bool = False  # import_step looks for changes only in a part that fails the gate, unless this is set
    samples_per_edge: int = 5  # points per edge when measuring how far a face moved
    samples_per_face: int = 5  # grid points per direction inside a face
    max_listed: int = 12  # ids listed in one message before "and N more"


@dataclass
class _Change:
    operation: str
    text: str  # "{faces}" is replaced by the faces involved, in the numbering asked for
    old_faces: list[int] = field(default_factory=list)
    new_faces: list[int] = field(default_factory=list)
    deviation: float | None = 0.0  # in shape units; None when it cannot be expressed as a distance


def within_allowed(deviation_m: float | None, allowed_m: float) -> bool:
    """True when a measured change is known and no larger than the allowed deviation."""
    return deviation_m is not None and deviation_m <= allowed_m * (1.0 + TOLERANCE_SLACK_REL)


def volume_changed(before: float | None, after: float | None) -> bool:
    """True when a volume changed by more than ``VOLUME_CHANGE_NEEDS_APPROVAL_REL``. None is "no closed body": losing one is
    a change; where there was none before, there is nothing to compare with."""
    if before is None:
        return False
    return after is None or abs(after - before) > VOLUME_CHANGE_NEEDS_APPROVAL_REL * abs(before)


@dataclass
class HealResult:
    """The healed shape, how the ids moved, and what changed."""

    shape: TopoDS_Shape  # the input object itself when nothing changed
    changed: bool
    face_map: dict[int, list[int]]  # input face id -> healed face ids (empty: the face is gone)
    body_map: dict[int, list[int]]  # input body id -> healed body ids
    options: HealOptions
    before: dict[str, Any]  # counts, validity, volume (also of each body), area, largest tolerance, free edges (shape units)
    after: dict[str, Any]
    changes: list[_Change] = field(default_factory=list)
    rewritten_faces: list[int] = field(default_factory=list)  # input ids: made anew, with no measurable difference

    def records(self, numbering: Numbering = "healed") -> list[HealingRecord]:
        """The changes as records; face ids are those of the healed shape or of the input shape."""
        scale, allowed = self.options.unit_scale_to_m, self.options.allowed_deviation
        out = []
        for c in self.changes:
            primary, other = (c.new_faces, c.old_faces) if numbering == "healed" else (c.old_faces, c.new_faces)
            other_label = "before healing" if numbering == "healed" else "after healing"
            if primary:
                faces = f"face(s) {_ids(primary, self.options.max_listed)}"
            elif other:
                faces = f"face(s) {_ids(other, self.options.max_listed)} of the shape {other_label}"
            else:
                faces = "no particular face"
            deviation = None if c.deviation is None else c.deviation * scale
            out.append(
                HealingRecord(
                    operation=c.operation,
                    message=c.text.format(faces=faces),
                    where=sorted(primary),
                    max_deviation=deviation,
                    within_tolerance=within_allowed(deviation, allowed),
                )
            )
        return out

    @property
    def within_tolerance(self) -> bool:
        """True when no change is larger than the allowed deviation."""
        return all(r.within_tolerance for r in self.records())

    @property
    def changed_bodies(self) -> list[int]:
        """Input ids of the bodies whose own volume changed by more than the fraction that needs no approval. A body that was
        merged with another one is left to the total."""
        users = Counter(j for new in self.body_map.values() for j in new)
        old, new = self.before["body_volumes"], self.after["body_volumes"]
        out = []
        for i, became in sorted(self.body_map.items()):
            if all(users[j] == 1 for j in became) and volume_changed(old[i - 1], sum(new[j - 1] for j in became) if became else None):
                out.append(i)
        return out

    @property
    def volume_within_limit(self) -> bool:
        """False when the volume of the part or of one of its bodies changed by more than ``VOLUME_CHANGE_NEEDS_APPROVAL_REL``."""
        return not volume_changed(self.before["volume"], self.after["volume"]) and not self.changed_bodies

    @property
    def needs_approval(self) -> bool:
        """True when a surface moved too far or the volume changed too much for the repair to be made without the owner."""
        return self.changed and not (self.within_tolerance and self.volume_within_limit)

    @property
    def max_deviation_m(self) -> float | None:
        """The largest measured change in metres (None when a change has no measurable size)."""
        values = [c.deviation for c in self.changes]
        if any(v is None for v in values):
            return None
        return max((v for v in values if v is not None), default=0.0) * self.options.unit_scale_to_m


def heal_shape(shape: TopoDS_Shape, options: HealOptions | None = None) -> tuple[TopoDS_Shape, list[HealingRecord]]:
    """Heal a copy of ``shape``; returns the healed shape and one record per change (ids of the healed shape)."""
    result = heal_shape_detailed(shape, options)
    return result.shape, result.records("healed")


def heal_shape_detailed(shape: TopoDS_Shape, options: HealOptions | None = None) -> HealResult:
    """Heal a copy of ``shape`` and keep the id maps and before/after figures as well as the records."""
    options = options or HealOptions()
    scale = options.unit_scale_to_m
    work = BRepBuilderAPI_Copy(shape, True, False).Shape()
    before = _stats(work)
    stages: list[Callable[[TopoDS_Shape], TopoDS_Shape]] = []
    changes: list[_Change] = []
    current = work
    sew_change: _Change | None = None

    if options.sew and before["free_edges"] > 0:
        sewing = BRepBuilderAPI_Sewing(options.sew_tolerance / scale)
        sewing.Add(current)
        sewing.Perform()
        sewn = sewing.SewedShape()
        if not sewn.IsNull():

            def sew_image(s: TopoDS_Shape, sewing: BRepBuilderAPI_Sewing = sewing) -> TopoDS_Shape:
                if sewing.IsModified(s):
                    return sewing.Modified(s)
                if sewing.IsModifiedSubShape(s):
                    return sewing.ModifiedSubShape(s)
                return s

            stages.append(sew_image)
            free_after = _free_edges(sewn)
            if free_after != before["free_edges"] or sewing.NbDeletedFaces():
                sew_change = _Change(
                    "sew",
                    f"Sewing joined faces along {sewing.NbContigousEdges()} shared edge(s): free edges went from "
                    f"{before['free_edges']} to {free_after} (gaps up to {length_text(options.sew_tolerance)} may be closed). "
                    "Faces involved: {faces}.",
                    old_faces=_faces_with_free_edges(work),
                )
                changes.append(sew_change)
            current = sewn

    if options.fix_shape:
        fixer = ShapeFix_Shape(current)
        fixer.SetPrecision(options.precision / scale)
        fixer.SetMinTolerance(options.precision / scale)
        fixer.SetMaxTolerance(options.max_tolerance / scale)
        fixer.Perform()
        fixed = fixer.Shape()
        if not fixed.IsNull():
            context = fixer.Context()
            stages.append(lambda s, context=context: context.Apply(s))
            current = fixed

    made_from: list[TopoDS_Shape] = []
    if options.make_solids:
        current, made_from = _solids_from_closed_shells(current)

    after = _stats(current)
    face_map, body_map, found, rewritten = _compare(work, current, stages, before, after, options)
    new_map = shape_map(current, TopAbs_FACE)
    if made_from:
        ids = sorted({new_map.FindIndex(f) for shell in made_from for f in items(shape_map(shell, TopAbs_FACE))} - {0})
        changes.append(
            _Change(
                "make_solid",
                f"{len(made_from)} closed shell(s) that were not solid bodies were turned into solid bodies ({{faces}}). No surface moved.",
                new_faces=ids,
            )
        )
    if sew_change is not None:
        sew_change.new_faces = sorted({j for i in sew_change.old_faces for j in face_map.get(i, [])})
        moved = [c.deviation for c in found if c.operation in ("rebuild_face", "raise_tolerance")]
        sew_change.deviation = None if any(d is None for d in moved) else max((d for d in moved if d is not None), default=0.0)
    changes += found
    if not changes and after["valid"] and not before["valid"]:
        # a repair that no figure of the faces shows, such as an edge whose curve on a surface was worked out again
        touched = rewritten or [i for i, f in enumerate(items(shape_map(work, TopAbs_FACE)), start=1) if not BRepCheck_Analyzer(f, True).IsValid()]
        changes.append(
            _Change(
                "rewrite_face",
                f"{len(touched)} face(s) were made anew with no measurable difference: {{faces}}. The shape was not valid before and is now. No surface moved.",
                old_faces=touched, new_faces=sorted({j for i in touched for j in face_map.get(i, [])}),
            )  # fmt: skip
        )
        rewritten = []
    if not changes:
        identity_faces = {i: [i] for i in range(1, before["counts"]["faces"] + 1)}
        identity_bodies = {i: [i] for i in range(1, before["counts"]["solids"] + 1)}
        return HealResult(shape, False, identity_faces, identity_bodies, options, before, before)
    return HealResult(current, True, face_map, body_map, options, before, after, changes, rewritten)


def remap_names(names: dict[int, str], id_map: dict[int, list[int]]) -> dict[int, str]:
    """Carry names from the input ids to the healed ids (a face split in two names both parts)."""
    out: dict[int, str] = {}
    for old, name in sorted(names.items()):
        for new in id_map.get(old, []):
            out.setdefault(new, name)
    return dict(sorted(out.items()))


def changed_names(names: dict[int, str], id_map: dict[int, list[int]]) -> dict[str, dict[str, Any]]:
    """The face names that no longer stand for the faces they were given to, each with what happened, in plain words.

    A name is listed when a face it was on is gone, or was joined with a face that did not carry it. A face that was
    only split, turned or numbered anew keeps its name on the same surface and is not listed.
    """
    carriers: dict[int, list[int]] = {}
    for old, new_ids in id_map.items():
        for new in new_ids:
            carriers.setdefault(new, []).append(old)
    after = remap_names(names, id_map)
    out: dict[str, dict[str, Any]] = {}
    for name in sorted(set(names.values())):
        before = sorted(i for i, n in names.items() if n == name)
        now = sorted(i for i, n in after.items() if n == name)
        gone = [i for i in before if not id_map.get(i)]
        reached = sorted({j for i in before for j in id_map.get(i, [])})
        joined = [j for j in reached if any(names.get(i) != name for i in carriers[j])]
        said = []
        if gone:
            said.append(f"{len(gone)} of the {len(before)} face(s) that carried it {'is' if len(gone) == 1 else 'are'} gone")
        if joined:
            others = sorted({names[i] for j in joined for i in carriers[j] if names.get(i, name) != name})
            said.append("its face was joined with " + (f"the one named {', '.join(repr(o) for o in others)}" if others else "a face without that name"))
        if said:
            out[name] = {"what": " and ".join(said), "faces_before": before, "faces_after": now}
    return out


def reader_repair_records(
    strict_shape: TopoDS_Shape, repaired_shape: TopoDS_Shape, faces: Iterable[int], options: HealOptions | None = None
) -> list[HealingRecord]:
    """What the STEP reader's parameter-space repairs changed on the given faces, with the measured movement.

    ``strict_shape`` is the read with every fix off, ``repaired_shape`` the read actually used; both
    number their faces the same way (see ``fea.geometry.importer.read_step``).
    """
    options = options or HealOptions()
    faces = sorted(faces)
    if not faces:
        return []
    before, after = shape_map(strict_shape, TopAbs_FACE), shape_map(repaired_shape, TopAbs_FACE)
    measured = [_boundary_deviation(before.FindKey(i), after.FindKey(i), options) for i in faces]
    worst = None if any(d is None for d in measured) else max(d for d in measured if d is not None)
    deviation = None if worst is None else worst * options.unit_scale_to_m
    moved = "the movement could not be measured" if deviation is None else f"the largest measured movement is {length_text(deviation)}"
    grown = max(_sub_tolerance(after.FindKey(i)) - _sub_tolerance(before.FindKey(i)) for i in faces) * options.unit_scale_to_m
    looser = f" Their tolerance grew by up to {length_text(grown)}." if grown > options.precision else ""
    message = (
        f"The STEP reader worked out how the boundary loops of {len(faces)} face(s) ({_ids(faces, options.max_listed)}) run on "
        "their surfaces (direction, pole points, seams and curves in surface coordinates): the file leaves that open or gives "
        f"it wrongly. Edges and surfaces are those of the file; {moved}.{looser}"
    )
    return [
        HealingRecord(
            operation="reader_boundary_direction",
            message=message,
            where=faces,
            max_deviation=deviation,
            within_tolerance=within_allowed(deviation, options.allowed_deviation),
        )
    ]


# ----------------------------------------------------------------------------- measuring
def _ids(ids: Iterable[int], limit: int) -> str:
    ids = list(ids)
    text = ", ".join(str(i) for i in ids[:limit])
    return text if len(ids) <= limit else f"{text} and {len(ids) - limit} more"


def _free_edges(shape: TopoDS_Shape) -> int:
    return sum(1 for _, n in edge_use_counts(shape) if n == 1)


def _faces_with_free_edges(shape: TopoDS_Shape) -> list[int]:
    free = ShapeMap()
    for edge, n in edge_use_counts(shape):
        if n == 1:
            free.Add(edge)
    out = []
    for i, face in enumerate(items(shape_map(shape, TopAbs_FACE)), start=1):
        if any(free.Contains(e) for e in items(shape_map(face, TopAbs_EDGE))):
            out.append(i)
    return out


def _sub_tolerance(shape: TopoDS_Shape) -> float:
    """The largest tolerance among a shape's vertices, edges and faces."""
    largest = 0.0
    for v in items(shape_map(shape, TopAbs_VERTEX)):
        largest = max(largest, BRep_Tool.Tolerance_s(TopoDS.Vertex(v)))
    for e in items(shape_map(shape, TopAbs_EDGE)):
        largest = max(largest, BRep_Tool.Tolerance_s(TopoDS.Edge(e)))
    for f in items(shape_map(shape, TopAbs_FACE)):
        largest = max(largest, BRep_Tool.Tolerance_s(TopoDS.Face(f)))
    return largest


def _stats(shape: TopoDS_Shape) -> dict[str, Any]:
    """Figures for the before/after comparison, in shape units."""
    kinds = {
        "solids": TopAbs_SOLID,
        "shells": TopAbs_SHELL,
        "faces": TopAbs_FACE,
        "wires": TopAbs_WIRE,
        "edges": TopAbs_EDGE,
        "vertices": TopAbs_VERTEX,
    }
    volumes = [volume_of(s) for s in items(shape_map(shape, TopAbs_SOLID))]
    return {
        "counts": {name: shape_map(shape, kind).Extent() for name, kind in kinds.items()},
        "valid": bool(BRepCheck_Analyzer(shape, True).IsValid()),
        "volume": sum(volumes) if volumes else None,
        "body_volumes": volumes,
        "area": area_of(shape),
        "max_tolerance": _sub_tolerance(shape),
        "free_edges": _free_edges(shape),
    }


def _solids_from_closed_shells(shape: TopoDS_Shape) -> tuple[TopoDS_Shape, list[TopoDS_Shape]]:
    """Replace each closed shell that sits outside a solid by a solid; returns the new shape and those shells."""
    in_solids = ShapeMap()
    for solid in items(shape_map(shape, TopAbs_SOLID)):
        TopExp.MapShapes_s(solid, TopAbs_SHELL, in_solids)
    made: list[TopoDS_Shape] = []

    def rebuild(s: TopoDS_Shape) -> TopoDS_Shape:
        kind = s.ShapeType()
        if kind == TopAbs_SHELL and not in_solids.Contains(s) and shape_map(s, TopAbs_FACE).Extent() > 0:
            counts = [n for _, n in edge_use_counts(s)]
            if counts and all(n == 2 for n in counts):
                solid = ShapeFix_Solid().SolidFromShell(TopoDS.Shell(s))
                if not solid.IsNull():
                    made.append(s)
                    return solid
            return s
        if kind != TopAbs_COMPOUND:  # only compounds are looked into; solids and loose faces stay as they are
            return s
        builder, group = BRep_Builder(), TopoDS_Compound()
        builder.MakeCompound(group)
        children = TopoDS_Iterator(s)
        while children.More():
            builder.Add(group, rebuild(children.Value()))
            children.Next()
        return group

    rebuilt = rebuild(shape)
    return (rebuilt, made) if made else (shape, [])


def _edge_points(edges: Iterable[TopoDS_Shape], options: HealOptions) -> list[gp_Pnt]:
    """Points along each edge."""
    points: list[gp_Pnt] = []
    for edge in edges:
        if BRep_Tool.Degenerated_s(TopoDS.Edge(edge)):
            continue
        try:
            curve = BRepAdaptor_Curve(TopoDS.Edge(edge))
            first, last = curve.FirstParameter(), curve.LastParameter()
            if not (math.isfinite(first) and math.isfinite(last)):
                continue
            n = max(2, options.samples_per_edge)
            points += [curve.Value(first + (last - first) * k / (n - 1)) for k in range(n)]
        except Exception as exc:  # noqa: BLE001 - an edge without a usable curve gives no samples
            log.debug("no samples on an edge: %s", exc)
    return points


def _interior_points(face: TopoDS_Shape, options: HealOptions) -> list[gp_Pnt]:
    """Points on a grid inside a face."""
    points: list[gp_Pnt] = []
    try:
        topo_face = TopoDS.Face(face)
        umin, umax, vmin, vmax = BRepTools.UVBounds_s(topo_face)
        if not all(math.isfinite(x) for x in (umin, umax, vmin, vmax)):
            return points
        surface = BRepAdaptor_Surface(topo_face, False)
        n = max(1, options.samples_per_face)
        for i in range(n):
            for j in range(n):
                u, v = umin + (umax - umin) * (i + 0.5) / n, vmin + (vmax - vmin) * (j + 0.5) / n
                if BRepClass_FaceClassifier(topo_face, gp_Pnt2d(u, v), 1e-9).State() == TopAbs_IN:
                    points.append(surface.Value(u, v))
    except Exception as exc:  # noqa: BLE001 - boundary samples still stand
        log.debug("no interior samples on a face: %s", exc)
    return points


def _farthest(points: list[gp_Pnt], target: TopoDS_Shape) -> float | None:
    """The largest distance from the points to a shape; None if there is nothing to measure."""
    worst: float | None = None
    for p in points:
        dist = BRepExtrema_DistShapeShape(BRepBuilderAPI_MakeVertex(p).Vertex(), target)
        if dist.IsDone():
            worst = max(worst or 0.0, dist.Value())
    return worst


def _group(shapes: list[TopoDS_Shape]) -> TopoDS_Shape:
    if len(shapes) == 1:
        return shapes[0]
    builder, group = BRep_Builder(), TopoDS_Compound()
    builder.MakeCompound(group)
    for s in shapes:
        builder.Add(group, s)
    return group


def _worst(values: list[float | None]) -> float | None:
    return None if not values or any(v is None for v in values) else max(v for v in values if v is not None)


def _face_deviation(old: TopoDS_Shape, new: list[TopoDS_Shape], options: HealOptions) -> float | None:
    """Two-sided sampled distance between a face before healing and what replaced it."""
    target = _group(new)

    def points(face: TopoDS_Shape) -> list[gp_Pnt]:
        return _edge_points(items(shape_map(face, TopAbs_EDGE)), options) + _interior_points(face, options)

    forward = _farthest(points(old), target)
    backward = [_farthest(points(f), old) for f in new]
    return _worst([forward, *backward])


def _boundary_deviation(old: TopoDS_Shape, new: TopoDS_Shape, options: HealOptions) -> float | None:
    """How far edges and surface moved between two versions of a face whose covered side may differ.

    The outlines are compared both ways (a seam put in or taken out lies inside the face and is not part of
    its outline) and points inside the new face with the old face's surface, so a face that covered
    "everything except its area" before does not read as a movement.
    """
    old_edges, new_edges = outline_edges(old), outline_edges(new)
    values: list[float | None] = []
    if old_edges or new_edges:  # a whole sphere has no outline
        if not (old_edges and new_edges):
            return None
        values = [_farthest(_edge_points(new_edges, options), _group(old_edges)), _farthest(_edge_points(old_edges, options), _group(new_edges))]
    try:
        surface = BRep_Tool.Surface_s(TopoDS.Face(old))
        inside = 0.0
        for p in _interior_points(new, options):
            projection = GeomAPI_ProjectPointOnSurf(p, surface)
            if projection.NbPoints() < 1:
                return None
            inside = max(inside, projection.LowerDistance())
        values.append(inside)
    except Exception as exc:  # noqa: BLE001 - a surface that cannot be projected onto leaves the movement unknown
        log.debug("could not project onto a surface: %s", exc)
        return None
    return _worst(values)


def _face_figures(face: TopoDS_Shape) -> tuple[float, float, tuple[float, float, float], int, int]:
    """Signed area, boundary length, centroid, edge count and vertex count of a face."""
    props = GProp_GProps()
    BRepGProp.SurfaceProperties_s(face, props)
    c = props.CentreOfMass()
    edges, vertices = shape_map(face, TopAbs_EDGE).Extent(), shape_map(face, TopAbs_VERTEX).Extent()
    return props.Mass(), length_of(face), (c.X(), c.Y(), c.Z()), edges, vertices


def _same_geometry(a: tuple, b: tuple, size: float) -> bool:
    """True when two faces agree in area, boundary length, centroid and edge and vertex counts."""
    tol = SAME_GEOMETRY_REL_TOL
    return (
        a[3:] == b[3:]
        and abs(a[0] - b[0]) <= tol * max(abs(a[0]), abs(b[0]))
        and abs(a[1] - b[1]) <= tol * max(abs(a[1]), abs(b[1]))
        and math.dist(a[2], b[2]) <= tol * size
    )


# ----------------------------------------------------------------------------- comparing before and after
def _compare(
    old_shape: TopoDS_Shape,
    new_shape: TopoDS_Shape,
    stages: list[Callable[[TopoDS_Shape], TopoDS_Shape]],
    before: dict[str, Any],
    after: dict[str, Any],
    options: HealOptions,
) -> tuple[dict[int, list[int]], dict[int, list[int]], list[_Change], list[int]]:
    """Follow every face through the healing steps and describe what happened to it; last, the faces made anew unchanged."""
    scale = options.unit_scale_to_m
    old_faces = items(shape_map(old_shape, TopAbs_FACE))
    new_map = shape_map(new_shape, TopAbs_FACE)
    new_faces = items(new_map)
    size = max(math.sqrt(abs(before["area"])), 1e-300)  # a length scale of the model, in shape units
    negligible = SAME_GEOMETRY_REL_TOL * size

    face_map: dict[int, list[int]] = {}
    for i, face in enumerate(old_faces, start=1):
        images = [face]
        for stage in stages:
            step: list[TopoDS_Shape] = []
            for s in images:
                image = stage(s)
                if image is None or image.IsNull():
                    continue
                step += [image] if image.ShapeType() == TopAbs_FACE else items(shape_map(image, TopAbs_FACE))
            images = step
        face_map[i] = sorted({new_map.FindIndex(s) for s in images} - {0})
    claimed = {j for ids in face_map.values() for j in ids}
    added = [j for j in range(1, len(new_faces) + 1) if j not in claimed]
    removed = [i for i, ids in face_map.items() if not ids]

    # bodies follow their faces
    old_solids, new_solids = items(shape_map(old_shape, TopAbs_SOLID)), items(shape_map(new_shape, TopAbs_SOLID))
    new_owner: dict[int, int] = {}
    for b, solid in enumerate(new_solids, start=1):
        for f in items(shape_map(solid, TopAbs_FACE)):
            new_owner[new_map.FindIndex(f)] = b
    old_map = shape_map(old_shape, TopAbs_FACE)
    body_map: dict[int, list[int]] = {}
    old_body_faces: dict[int, list[int]] = {}
    for b, solid in enumerate(old_solids, start=1):
        ids = [old_map.FindIndex(f) for f in items(shape_map(solid, TopAbs_FACE))]
        old_body_faces[b] = ids
        body_map[b] = sorted({new_owner[j] for i in ids for j in face_map.get(i, []) if j in new_owner})

    changes: list[_Change] = []

    # bodies that were inside out
    turned_faces: set[int] = set()
    for b, solid in enumerate(old_solids, start=1):
        targets = body_map[b]
        if len(targets) == 1 and volume_of(solid) < 0.0 < volume_of(new_solids[targets[0] - 1]):
            turned_faces |= set(old_body_faces[b])
            new_ids = sorted({j for i in old_body_faces[b] for j in face_map.get(i, [])})
            changes.append(
                _Change(
                    "turn_body",
                    f"Body {b} was inside out (negative volume); its faces ({{faces}}) were turned to point outward. No surface moved.",
                    old_faces=old_body_faces[b], new_faces=new_ids,
                )  # fmt: skip
            )

    # bodies that came apart
    for b, targets in body_map.items():
        if len(targets) < 2:
            continue
        new_ids = sorted({j for i in old_body_faces[b] for j in face_map.get(i, [])})
        changes.append(
            _Change(
                "split_body",
                f"Body {b} was split into {len(targets)} bodies (now bodies {', '.join(str(x) for x in targets)}; {{faces}}): its faces "
                "met along an edge shared by more than two of them. No surface moved, but the part now counts as "
                f"{len(targets)} bodies, and how they are joined is an assumption.",
                old_faces=old_body_faces[b], new_faces=new_ids, deviation=None,
            )  # fmt: skip
        )

    # bodies that stopped being solids
    for b, targets in body_map.items():
        if targets:
            continue
        ids = old_body_faces[b]
        new_ids = sorted({j for i in ids for j in face_map.get(i, [])})
        changes.append(
            _Change(
                "drop_solid",
                f"Body {b} is not a closed volume, so it is no longer treated as a solid body: its faces ({{faces}}) are now "
                "an open shell. No surface moved.",
                old_faces=ids, new_faces=new_ids,
            )  # fmt: skip
        )

    flipped: list[tuple[int, int]] = []
    reversed_boundary: list[tuple[int, int, float | None]] = []
    rebuilt: list[tuple[int, list[int], float | None, str]] = []
    rewritten: list[int] = []
    for i, ids in face_map.items():
        if not ids:
            continue
        old = old_faces[i - 1]
        targets = [new_faces[j - 1] for j in ids]
        if len(ids) == 1 and targets[0].IsPartner(old):  # the very same face, possibly turned over
            if targets[0].Orientation() != old.Orientation() and i not in turned_faces:
                flipped.append((i, ids[0]))
            continue
        f0 = _face_figures(old)
        if len(ids) == 1:
            f1 = _face_figures(targets[0])
            if _same_geometry(f0, f1, size):  # rebuilt, but nothing measurable differs
                if targets[0].Orientation() != old.Orientation() and i not in turned_faces:
                    flipped.append((i, ids[0]))
                else:
                    rewritten.append(i)
                continue
            if f0[0] * f1[0] < 0.0 and abs(f0[0] + f1[0]) <= 1e-6 * max(abs(f0[0]), abs(f1[0])):
                reversed_boundary.append((i, ids[0], _boundary_deviation(old, targets[0], options)))
                continue
        deviation = _face_deviation(old, targets, options)
        a0, a1 = f0[0], sum(area_of(t) for t in targets)
        notes = []
        if len(ids) > 1:
            notes.append(f"split into {len(ids)} faces")
        e1 = sum(shape_map(t, TopAbs_EDGE).Extent() for t in targets)
        if f0[3] != e1:
            notes.append(f"edges {f0[3]} -> {e1}")
        if abs(a1 - a0) > 1e-9 * max(abs(a0), abs(a1), 1e-300):
            notes.append(f"area {a0 * scale**2:.6g} -> {a1 * scale**2:.6g} m^2")
        if not notes and deviation is not None and deviation <= negligible:
            rewritten.append(i)
            continue
        rebuilt.append((i, ids, deviation, ", ".join(notes)))

    if flipped:
        changes.append(
            _Change(
                "flip_face",
                f"{len(flipped)} face(s) pointed the wrong way in their shell and were flipped: {{faces}}. No surface moved.",
                old_faces=[i for i, _ in flipped], new_faces=[j for _, j in flipped],
            )  # fmt: skip
        )
    if reversed_boundary:
        worst = _worst([d for _, _, d in reversed_boundary])
        moved = "the movement could not be measured" if worst is None else f"the largest measured movement is {length_text(worst * scale)}"
        changes.append(
            _Change(
                "reverse_boundary",
                f"The boundary loop of {len(reversed_boundary)} face(s) ran the wrong way round, so each covered everything "
                f"except its intended area; the loops were reversed: {{faces}}. Edges and surfaces stayed where they were; {moved}.",
                old_faces=[i for i, _, _ in reversed_boundary], new_faces=[j for _, j, _ in reversed_boundary],
                deviation=worst,
            )  # fmt: skip
        )
    if rebuilt:
        worst = _worst([d for _, _, d, _ in rebuilt])
        notes = sorted({n for _, _, _, n in rebuilt if n})
        detail = f" ({'; '.join(notes[:4])})" if notes else ""
        moved = "it could not be measured how far they moved" if worst is None else f"the largest movement is {length_text(worst * scale)}"
        changes.append(
            _Change(
                "rebuild_face",
                f"{len(rebuilt)} face(s) were rebuilt{detail}: {{faces}}; {moved}.",
                old_faces=[i for i, _, _, _ in rebuilt], new_faces=sorted({j for _, ids, _, _ in rebuilt for j in ids}),
                deviation=worst,
            )  # fmt: skip
        )
    if removed:
        sizes = [_width(old_faces[i - 1]) for i in removed]
        changes.append(
            _Change(
                "remove_face",
                f"{len(removed)} face(s) were removed: {{faces}} (the widest was {length_text(max(sizes) * scale)} across).",
                old_faces=removed, deviation=max(sizes),
            )  # fmt: skip
        )
    if added:
        sizes = [_width(new_faces[j - 1]) for j in added]
        changes.append(
            _Change(
                "add_face",
                f"{len(added)} face(s) were created: {{faces}} (the widest is {length_text(max(sizes) * scale)} across).",
                new_faces=added, deviation=max(sizes),
            )  # fmt: skip
        )

    if after["counts"]["shells"] != before["counts"]["shells"]:
        changes.append(
            _Change(
                "regroup_shells",
                f"The faces were regrouped: {before['counts']['shells']} shell(s) before, {after['counts']['shells']} after. "
                "No surface moved.",
            )
        )

    growth = after["max_tolerance"] - before["max_tolerance"]
    if growth > 1e-12 * max(1.0, before["max_tolerance"]):
        loose = [j for j, f in enumerate(new_faces, start=1) if _sub_tolerance(f) > before["max_tolerance"] * (1.0 + 1e-12)]
        changes.append(
            _Change(
                "raise_tolerance",
                f"The largest tolerance grew from {length_text(before['max_tolerance'] * scale)} to "
                f"{length_text(after['max_tolerance'] * scale)} ({{faces}}): gaps up to that size are now treated as closed.",
                new_faces=loose, deviation=growth,
            )  # fmt: skip
        )

    renumbered = {i: ids[0] for i, ids in face_map.items() if len(ids) == 1 and ids[0] != i}
    if renumbered:
        pairs = [f"{i}->{j}" for i, j in list(renumbered.items())[: options.max_listed]]
        more = f" and {len(renumbered) - len(pairs)} more" if len(renumbered) > len(pairs) else ""
        changes.append(
            _Change(
                "renumber_faces",
                f"{len(renumbered)} face(s) changed number (before->after: {', '.join(pairs)}{more}); face names follow the faces.",
                old_faces=list(renumbered), new_faces=list(renumbered.values()),
            )  # fmt: skip
        )
    return face_map, body_map, changes, rewritten


def _width(shape: TopoDS_Shape) -> float:
    """A size for a face that appeared or vanished: its width, 2 x area / perimeter."""
    perimeter = length_of(shape)
    if perimeter <= 0.0:
        return 0.0
    return 2.0 * abs(area_of(shape)) / perimeter
