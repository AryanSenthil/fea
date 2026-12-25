"""Shared by the geometry commands: read a stored geometry record, and put its faces, checks and healing in words.

This module registers no command. Everything here works from ``geometry/<id>/geometry.json`` and ``import.json``
alone: it never imports OpenCascade (OCP), VTK or Gmsh, because the short commands run inside the engine process.
``fea.geometry.store`` and ``fea.geometry.gate`` import OCP when they load, so the few names needed from them are
repeated here and ``tests/commands/test_geometry_commands.py`` checks that they still agree.
"""

from __future__ import annotations

import json
import logging
import math
import re
import shutil
import time
import uuid
from collections.abc import Iterable, Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field, ValidationError

from fea.commands._resultio import int_ranges, js, listed
from fea.core.errors import FeaError, GeometryError, InputError, NotFoundError, SelectionError
from fea.core.geometry import (
    BodyInfo,
    FaceInfo,
    FacesByCylinder,
    FacesByExtreme,
    FacesById,
    FacesByName,
    FacesByPlane,
    FaceSelector,
    FacesNearest,
    GateCheck,
    GeometryModel,
    HealingRecord,
)
from fea.core.workspace import Workspace

log = logging.getLogger(__name__)

# ------------------------------------------------------------ named constants (the owner may change them)
#: An MCP client gets no text copy of an answer whose JSON is longer than 20,000 characters
#: (``fea.interfaces.mcp.TEXT_JSON_MAX_CHARS``). Lists stop at this size, which leaves room for the rest of the answer.
LIST_CHARS = 16_000
#: The same for a list inside the result of a job, whose answer also carries the job record.
JOB_LIST_CHARS = 9_000
#: Longest text of face ids written as ranges, and longest message of a check or a healing change.
RANGES_CHARS = 1_500
MESSAGE_CHARS = 900
#: Extra data of a check is shown when its JSON is no longer than this.
DETAILS_CHARS = 500
#: Lengths in lists are rounded to this many decimals of a metre (1 nm), areas and volumes to this many digits.
LENGTH_DECIMALS = 9
SIZE_DIGITS = 7

# ------------------------------------------------------------ names shared with fea.geometry (checked by a test)
RECORD_NAME = "geometry.json"
IMPORT_LOG_NAME = "import.json"
PROPOSED_PREFIX = "proposed:"
PROPOSED_WORDS = "Proposed, not applied: "
READER_PREFIX = "reader_"
#: A repair that changes the volume by more than this fraction waits for geometry.accept_healing, also when nothing moved.
VOLUME_CHANGE_NEEDS_APPROVAL_REL = 0.01
#: Limits of the geometry check that ``geometry.import`` can change, with the engine's defaults.
GATE_DEFAULTS: dict[str, Any] = {
    "min_size_m": 1e-3,
    "max_size_m": 50.0,
    "expected_unit_scale_to_m": 1e-3,
    "tolerance_fail_rel": 1e-3,
    "tiny_edge_rel": 1e-5,
    "sliver_face_rel": 1e-5,
    "face_area_mismatch_rel": 0.3,
    "check_self_intersection": True,
    "self_intersection_time_limit_s": 60.0,
    "check_overlap": True,
    "overlap_time_limit_s": 60.0,
    "unchecked_severity": "warn",
}
#: Which way each of these limits lets a worse model through. "other": any other value silences a warning that the
#: default gives. For a check that can be switched off, and for the severity, the lower value is the milder one.
LOOSER: dict[str, Literal["lower", "higher", "other"]] = {
    "min_size_m": "lower",
    "max_size_m": "higher",
    "expected_unit_scale_to_m": "other",
    "tolerance_fail_rel": "higher",
    "tiny_edge_rel": "lower",
    "sliver_face_rel": "lower",
    "face_area_mismatch_rel": "higher",
    "check_self_intersection": "lower",
    "self_intersection_time_limit_s": "lower",
    "check_overlap": "lower",
    "overlap_time_limit_s": "lower",
    "unchecked_severity": "lower",
}
_SEVERITY_RANK = {"info": 0, "warn": 1, "fail": 2}
#: Unit of ``value`` and ``limit`` of each check; "1" is a count or a ratio. A check that is missing here is shown without a unit.
CHECK_UNITS: dict[str, str] = {
    **dict.fromkeys(
        ("no_solid", "body_count_mismatch", "loose_faces", "invalid_shape", "not_closed", "free_edge", "non_manifold_edge",
         "self_intersection", "surface_mesh", "face_area_mismatch", "step_transfer_failed", "reader_warnings", "names_not_utf8",
         "face_names_changed", "face_name_rule", "settled_measures"), "1"),
    **dict.fromkeys(
        ("scale_suspect", "tolerance_too_large", "tolerance_large", "tiny_edge", "small_edge", "sliver_face", "narrow_face",
         "file_uncertainty_large", "reader_repair", "healing", "healing_beyond_tolerance", "healing_needs_approval"), "m"),
    **dict.fromkeys(("non_positive_volume", "overlapping_bodies"), "m^3"),
    **dict.fromkeys(("self_intersection_not_checked", "overlap_not_checked"), "s"),
    "unit_not_mm": "m per file unit",
}

#: What a stored geometry took for granted, by the code of the check that says so. It goes into the first line of every answer
#: about the part, because a client may pass on no more than that line. "{size}": the bounding box in the unit of the file.
ASSUMED: dict[str, str] = {
    "unit_not_declared": "the file gives no length unit and was read as {unit}: check that the part really is {size}",
    "self_intersection_not_checked": "the part was not fully checked: the search for surfaces that cross themselves did not finish ({why})",
    "overlap_not_checked": "the part was not fully checked: the search for bodies that overlap did not finish ({why})",
}
#: Density for which the mass of a part is given, kg/m^3: 1 g/cm^3, so that the number is easy to scale.
UNIT_DENSITY = 1000.0
INCH = 0.0254

#: The checks' messages mention options of the Python functions in brackets; a client cannot use those.
_PYTHON_NAMES = re.compile(r" \((?:HealOptions|GateOptions)\.[^)]*\)")
_ID = re.compile(r"[a-z0-9][a-z0-9_\-]{0,127}")


def is_id(text: Any) -> bool:
    """Whether a text is an id as the stores write them: lower case letters, digits, '_' and '-', nothing around it."""
    return isinstance(text, str) and bool(_ID.fullmatch(text))


def check_id(given: Any, kind: str, example: str, lister: str) -> None:
    """Refuse an id that is not written as the stores write it, with the stored spelling in the hint when the text has one.

    Windows finds a folder whatever the case of its name, while what depends on an item and which job uses it are compared as
    text: an id in capitals, or with a space around it, would open the item and pass every guard that protects it."""
    if is_id(given):
        return
    plain = given.strip().lower() if isinstance(given, str) else ""
    if is_id(plain):
        raise InputError(f"invalid {kind} id {given!r}: an id is written in lower case, with nothing around it", code=f"bad_{kind}_id",
                         hint=f"write '{plain}'; {lister} shows the stored ones")
    raise InputError(f"invalid {kind} id {given!r}", code=f"bad_{kind}_id", hint=f"ids look like '{example}'; {lister} shows them")


# ---------------------------------------------------------------------------------------- stored records
class StoredGeometry:
    """One geometry of the workspace: its record and what the import did, both read from JSON."""

    def __init__(self, folder: Path, model: GeometryModel, import_log: dict[str, Any]):
        self.folder, self.model, self.import_log = folder, model, import_log

    @property
    def options(self) -> dict[str, Any]:
        """The options the file was imported with: ``expect_bodies``, ``heal``, ``gate``, ``heal_options``."""
        return self.import_log.get("options") or {}

    @property
    def shown(self) -> GeometryModel:
        """The record with the volumes and areas to show (``GeometryModel.measured``). Faces are picked and meshed with ``model``."""
        return self.model.measured()

    @property
    def created(self) -> str:
        """When it was imported, ISO 8601 in UTC."""
        return datetime.fromtimestamp(_imported_at(self.folder), UTC).isoformat(timespec="seconds")


def _imported_at(folder: Path) -> float:
    """Age of ``import.json``, which giving the geometry another name does not touch (seconds since 1970)."""
    path = folder / IMPORT_LOG_NAME
    return (path if path.is_file() else folder / RECORD_NAME).stat().st_mtime


def geometry_root(ws: Workspace) -> Path:
    return ws.root / "geometry"


def record_folders(ws: Workspace) -> list[Path]:
    """Folders with a complete import, newest first (the record is written last)."""
    root = geometry_root(ws)
    if not root.is_dir():
        return []
    found = [d for d in root.iterdir() if is_id(d.name) and (d / RECORD_NAME).is_file()]
    return sorted(found, key=lambda d: (_imported_at(d), d.name), reverse=True)


def find_folder(ws: Workspace, geometry_id: str) -> Path:
    """The folder of a stored geometry; an unknown id gives an error that lists the ids that exist."""
    check_id(geometry_id, "geometry", "geo_3f9a1c2b7d4e", "geometry.list")  # also keeps '..' and separators out of the path
    folder = ws.geometry_dir(geometry_id)
    if not (folder / RECORD_NAME).is_file():
        ids = [d.name for d in record_folders(ws)]
        hint = f"stored geometries, newest first: {listed(ids, 20)}" if ids else "this workspace holds no geometry yet; run geometry.import with a STEP file"
        raise NotFoundError(f"no geometry '{geometry_id}' in this workspace", code="unknown_geometry", hint=hint)
    return folder


def open_geometry(ws: Workspace, geometry_id: str) -> StoredGeometry:
    """Read a stored geometry without loading any CAD library."""
    folder = find_folder(ws, geometry_id)
    try:
        model = GeometryModel.model_validate_json((folder / RECORD_NAME).read_text(encoding="utf-8"))
    except (ValidationError, UnicodeDecodeError) as exc:
        raise GeometryError(f"the record of geometry '{geometry_id}' cannot be read: {str(exc).splitlines()[0]}", code="damaged_geometry",
                            hint="import the STEP file again; geometry.delete removes the damaged one") from exc
    # the workspace may have been moved since the import: the B-rep is the one beside the record
    model = model.model_copy(update={"brep_path": str(folder / Path(model.brep_path).name)})
    return StoredGeometry(folder, model, _read_log(folder))


def _read_log(folder: Path) -> dict[str, Any]:
    try:
        data = json.loads((folder / IMPORT_LOG_NAME).read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        log.warning("the import log of %s cannot be read: %s", folder.name, exc)
        return {}
    return data if isinstance(data, dict) else {}


def set_aside(folder: Path) -> Path:
    """Give a stored item a hidden name, so that it leaves every listing at once; returns where it is now."""
    trash = folder.with_name(f".{folder.name}.{uuid.uuid4().hex[:8]}.deleting")
    for attempt in range(5):
        try:
            folder.rename(trash)
            return trash
        except PermissionError as exc:  # another program reads a file in it, often only for a moment
            if attempt == 4:
                raise FeaError(f"'{folder.name}' is in use and cannot be removed", code="geometry_busy",
                               hint="wait for jobs that use it, close programs that show its files, then retry") from exc
            time.sleep(0.1)
    raise AssertionError("unreachable")


def remove_folders(folders: Sequence[Path]) -> None:
    """Delete stored items, all or none: when one is in use, the ones already set aside get their names back."""
    moved: list[tuple[Path, Path]] = []
    try:
        for folder in folders:
            moved.append((folder, set_aside(folder)))
    except (OSError, FeaError):
        for folder, trash in reversed(moved):
            trash.rename(folder)
        raise
    for _, trash in moved:
        shutil.rmtree(trash, ignore_errors=True)
        if trash.exists():
            log.warning("could not fully remove %s", trash)


# ------------------------------------------------------------------------------------------- small texts
def clip(text: str, limit: int) -> str:
    return text if len(text) <= limit else text[: limit - 3] + "..."


def ranges(ids: Iterable[int], limit: int = RANGES_CHARS) -> str:
    """Face ids as ``'1-4, 9'``; a very long list is cut at a comma and says how many ids are missing."""
    all_ids = sorted(set(ids))
    text = int_ranges(all_ids)
    if len(text) <= limit:
        return text
    head = text[:limit].rsplit(", ", 1)[0]
    last = int(head.rsplit(", ", 1)[-1].rsplit("-", 1)[-1])
    return f"{head} and {sum(i > last for i in all_ids)} more"


def counted(n: int, one: str, many: str | None = None) -> str:
    return f"{n} {one if n == 1 else many or one + 's'}"


def metres(values: Sequence[float]) -> list[float | None]:
    """Coordinates rounded to a nanometre; None for a number that is not finite."""
    return [round(v, LENGTH_DECIMALS) + 0.0 if math.isfinite(v) else None for v in values]


def sized(value: float | None) -> float | None:
    """An area or a volume with ``SIZE_DIGITS`` digits; None when unknown or not finite."""
    return None if value is None or not math.isfinite(value) else float(f"{value:.{SIZE_DIGITS}g}")


def direction(v: Sequence[float] | None) -> list[float | None] | None:
    return None if v is None else [round(c, 6) + 0.0 if math.isfinite(c) else None for c in v]


def size_text(model: GeometryModel) -> str:
    """The bounding box in the unit of the file, e.g. ``'100 x 50 x 20 mm'``."""
    k = 1.0 / model.unit_scale_to_m
    return " x ".join(f"{(model.bbox[i + 3] - model.bbox[i]) * k:.5g}" for i in range(3)) + f" {model.length_unit}"


def volume_of_bodies(model: GeometryModel) -> float | None:
    """Volume of all bodies, m^3; None when the part has no closed body."""
    return sized(sum(b.volume for b in model.bodies)) if model.bodies else None


def volume_text(model: GeometryModel) -> str:
    """The volume in the units a CAD system shows; for a part in inches also in cubic inches."""
    v = volume_of_bodies(model)
    if v is None:
        return "none: the part has no closed body"
    size = abs(v)
    metric = f"{v:.5g} m^3" if size >= 0.1 else f"{v * 1e6:.5g} cm^3" if size >= 1e-7 else f"{v * 1e9:.5g} mm^3"
    return f"{v / INCH**3:.5g} in^3 ({metric})" if model.length_unit == "inch" else metric


def mass_text(model: GeometryModel) -> str:
    """The mass for a density of 1 g/cm^3 (and of 1 lb/in^3 for a part in inches): multiply it by the density of the material."""
    v = volume_of_bodies(model)
    if v is None:
        return "none: the part has no closed body"
    kg = v * UNIT_DENSITY
    metric = f"{kg:.5g} kg" if abs(kg) >= 1.0 else f"{kg * 1e3:.5g} g"
    pounds = f"{v / INCH**3:.5g} lb for each 1 lb/in^3, or " if model.length_unit == "inch" else ""
    return f"{pounds}{metric} for each 1 g/cm^3 of density"


def compare_text(model: GeometryModel) -> str:
    """The one line that says to hold the import against the CAD system: nothing in the engine can tell a wrong unit or another part."""
    numbers = f"size {size_text(model)}, volume {volume_text(model)}, mass {mass_text(model)}"
    wrong = "" if model.gate.passed else " The part failed its check, so the volume and the mass can be wrong."
    return f"Compare with the CAD system before anything is computed: {numbers}. A difference means a wrong unit or a damaged file.{wrong}"


def fit(rows: Sequence[BaseModel], room: int) -> list[Any]:
    """The first rows whose JSON fits in ``room`` characters (always at least one)."""
    out: list[Any] = []
    for row in rows:
        room -= len(json.dumps(row.model_dump(mode="json"), ensure_ascii=False, separators=(",", ":"))) + 1
        if out and room < 0:
            break
        out.append(row)
    return out


# ------------------------------------------------------------------------------------------------ faces
FACE_ID_DOC = ("CAD face id, counted from 1. It stays the same for a stored geometry and is the number that loads, supports, contacts, mesh "
               "refinements and pictures use. A new import of a changed part or with healing can number the faces differently.")


class SurfaceCount(BaseModel):
    surface_type: str = Field(description="plane, cylinder, cone, sphere, torus, bspline or other.")
    count: int
    area: float | None = Field(description="Total area, m^2.")


class FaceRow(BaseModel):
    """One face, with numbers rounded to a nanometre; geometry.face gives every digit."""

    id: int = Field(description=FACE_ID_DOC)
    name: str | None = Field(description="Face name from the STEP file; null when the file gives none.")
    body: int = Field(description="Id of the body it belongs to; 0 when it belongs to no solid body.")
    surface_type: str
    area: float | None = Field(description="m^2")
    centroid: list[float | None] = Field(description="Area centroid (x, y, z), m. It lies off a curved face.")
    normal: list[float | None] | None = Field(description="Unit normal pointing out of the material; planes only.")
    axis: list[float | None] | None = Field(description="Unit direction of the axis; cylinders, cones and tori.")
    radius: float | None = Field(description="m. Cylinder or sphere radius; the larger radius of a torus.")
    is_hole: bool | None = Field(description="Cylinders: true when the face is the wall of a round hole.")
    description: str = Field(description="The face in words, in the length unit of the STEP file.")


def face_rows(model: GeometryModel, ids: Sequence[int]) -> list[FaceRow]:
    from fea.geometry.select import describe_faces  # NumPy and pint, no CAD library

    words = {d["id"]: d["description"] for d in describe_faces(model, list(ids))}
    return [FaceRow(id=f.id, name=f.name, body=f.body, surface_type=f.surface_type, area=sized(f.area), centroid=metres(f.centroid),
                    normal=direction(f.normal), axis=direction(f.axis_direction), radius=None if f.radius is None else metres([f.radius])[0],
                    is_hole=f.is_hole, description=words[f.id]) for f in (model.face(i) for i in ids)]


def surface_counts(faces: Iterable[FaceInfo]) -> list[SurfaceCount]:
    groups: dict[str, list[float]] = {}
    for f in faces:
        groups.setdefault(f.surface_type, []).append(f.area)
    return [SurfaceCount(surface_type=t, count=len(a), area=sized(math.fsum(a))) for t, a in sorted(groups.items(), key=lambda g: -len(g[1]))]


class HoleGroup(BaseModel):
    """Cylindrical faces with the same radius and axis direction."""

    radius: float = Field(description="m")
    diameter_text: str = Field(description="In the length unit of the STEP file.")
    is_hole: bool = Field(description="True: walls of round holes. False: outer cylinders, fillets and partial cylinders.")
    axis: list[float | None] | None
    count: int = Field(description="Faces. One hole can have more than one face.")
    faces: str = Field(description="Their face ids as ranges, e.g. '5-8, 12'.")


def hole_groups(model: GeometryModel) -> list[HoleGroup]:
    """The cylinders of a part, grouped by radius and axis: the quickest way to find bolt holes and bores."""
    groups: dict[tuple, list[FaceInfo]] = {}
    for f in model.faces:
        if f.surface_type == "cylinder" and f.radius is not None:
            axis = tuple(direction(f.axis_direction) or ())
            groups.setdefault((not f.is_hole, float(f"{f.radius:.6g}"), axis), []).append(f)
    k = 1.0 / model.unit_scale_to_m
    return [HoleGroup(radius=metres([radius])[0] or radius, diameter_text=f"{2 * radius * k:.5g} {model.length_unit}", is_hole=not outer,
                      axis=list(axis) or None, count=len(faces), faces=ranges(f.id for f in faces))
            for (outer, radius, axis), faces in sorted(groups.items(), key=lambda g: (g[0][0], g[0][1]))]


def named_faces(model: GeometryModel) -> dict[str, str]:
    """Face name -> the face ids that carry it, as ranges."""
    names: dict[str, list[int]] = {}
    for f in model.faces:
        if f.name:
            names.setdefault(f.name, []).append(f.id)
    return {n: ranges(ids) for n, ids in sorted(names.items())}


class BodyRow(BaseModel):
    id: int = Field(description="Body id, counted from 1; materials and body loads take it.")
    name: str | None = Field(description="Body name from the STEP file; null when the file gives none.")
    volume: float | None = Field(description="m^3")
    centroid: list[float | None] = Field(description="Centre of volume (x, y, z), m.")
    bbox_min: list[float | None] = Field(description="Smallest x, y, z, m.")
    bbox_max: list[float | None] = Field(description="Largest x, y, z, m.")
    n_faces: int
    faces: str = Field(description="Its face ids as ranges, e.g. '1-6'.")


def body_rows(bodies: Iterable[BodyInfo]) -> list[BodyRow]:
    return [BodyRow(id=b.id, name=b.name, volume=sized(b.volume), centroid=metres(b.centroid), bbox_min=metres(b.bbox[:3]), bbox_max=metres(b.bbox[3:]),
                    n_faces=len(b.face_ids), faces=ranges(b.face_ids)) for b in bodies]


# -------------------------------------------------------------------------------------------- selection
def _in_command_words(hint: str | None) -> str | None:
    """A hint of ``fea.geometry.select`` names Python functions; a client knows the commands."""
    return hint and hint.replace("call describe_faces to see every face", "geometry.faces lists every face").replace(
        "suggest_selectors(face_id) for rules that pick one face", "geometry.face suggests rules that pick one face")


def needs_cad_shape(model: GeometryModel, select: Any) -> bool:
    """Whether a rule can only be settled on the CAD shape, so that a short command has to leave it to a job."""
    from fea.geometry.select import NEEDS_SHAPE_CODE, resolve_faces

    try:
        resolve_faces(model, select, load_shape=False)
    except SelectionError as exc:
        return exc.code == NEEDS_SHAPE_CODE
    return False


def pick_faces(model: GeometryModel, select: FaceSelector, expect: int | None = None, *, load_cad: bool = False) -> list[int]:
    """Face ids picked by a rule. ``expect`` is the number of faces it must pick.

    Only a job may set ``load_cad``: it brings OpenCascade into the process. Without it a rule that needs the CAD
    shape is a ``SelectionError`` (``needs_cad_shape``) that names the job to use.
    """
    from fea.geometry.select import resolve_faces

    try:
        ids = resolve_faces(model, select, load_shape=load_cad)
    except SelectionError as exc:
        raise SelectionError(exc.message, code=exc.code, hint=_in_command_words(exc.hint), details=exc.details) from exc
    if expect is not None and len(ids) != expect:
        raise SelectionError(f"the rule picks {counted(len(ids), 'face')} ({ranges(ids, 300)}), not {expect}", code="unexpected_face_count",
                             hint="narrow or widen the rule, or correct 'expect'; geometry.highlight shows what it picks")
    return ids


def suggested_rules(model: GeometryModel, f: FaceInfo) -> list[dict[str, Any]]:
    """Rules that pick exactly this face, most tolerant of a design change first."""
    from fea.geometry.select import suggest_selectors

    return [rule.model_dump(mode="json", exclude_defaults=True) | {"by": rule.by} for rule in suggest_selectors(model, f.id, load_shape=False)]


def _way(v: Sequence[float]) -> str:
    """A direction in words: ``+Z`` for an axis, otherwise its components."""
    along = [i for i in range(3) if v[i] != 0]
    if len(along) == 1:
        return ("+" if v[along[0]] > 0 else "-") + "XYZ"[along[0]]
    return "(" + ", ".join(f"{c:.3g}" for c in v) + ")"


def rule_text(select: Any, model: GeometryModel) -> str:
    """A selection rule in a few words, for captions and questions; lengths in the unit of the STEP file."""

    def length(value: float) -> str:
        return f"{value / model.unit_scale_to_m:.5g} {model.length_unit}"

    if isinstance(select, FacesById):
        return "id"
    if isinstance(select, FacesByName):
        held = "" if select.rule is None else f", held against {rule_text(select.rule, model)}"
        return "name (" + listed([repr(n) for n in select.names], 5) + ")" + held
    if isinstance(select, FacesNearest):
        return f"the rule 'nearest to the point ({', '.join(length(c) for c in select.point)})'"
    if isinstance(select, FacesByExtreme):
        return f"the rule 'outermost flat face along {_way(select.direction)}'"
    if isinstance(select, FacesByPlane):
        where = "" if select.offset is None else f", {length(select.offset)} from the origin"
        return f"the rule 'flat faces facing {_way(select.normal)}{where}'"
    if isinstance(select, FacesByCylinder):
        radius = "" if select.radius is None else f" of radius {length(select.radius)}"
        axis = "" if select.axis is None else f" along {_way(select.axis)}"
        return f"the rule '{'round holes' if select.holes_only else 'cylindrical faces'}{radius}{axis}'"
    return "the rule 'inside a box'"


# ------------------------------------------------------------------------------------- checks and healing
class CheckRow(BaseModel):
    """One finding of the geometry check."""

    code: str = Field(description="Stable name of the check, e.g. free_edge. geometry.highlight takes it as 'check' to show the faces.")
    status: Literal["pass", "warn", "fail", "info"] = Field(description="fail: the model must not be simulated. warn: read it, it does not block.")
    message: str
    faces: str = Field(description="Face ids involved, as ranges; '' when no face is named.")
    value: float | None = Field(description="What was measured, in 'unit'.")
    limit: float | None = Field(description="The limit it was compared with, in 'unit'.")
    unit: str | None = Field(description="SI unit of value and limit; '1' is a count or a ratio; null when there is none.")
    details: dict[str, Any] | None = Field(None, description="Further data of the check, when it has any.")


def check_row(c: GateCheck) -> CheckRow:
    status = ("info" if c.severity == "info" else "pass") if c.passed else c.severity
    numbers = c.value is not None or c.limit is not None
    details = js(c.details) if c.details else None
    if details and len(json.dumps(details)) > DETAILS_CHARS:
        details = {"left_out": "too long for this answer; it is in the geometry's geometry.json"}
    message = _PYTHON_NAMES.sub("", c.message)
    return CheckRow(code=c.code, status=status, message=clip(message, MESSAGE_CHARS), faces=ranges(c.where), value=js(c.value), limit=js(c.limit),
                    unit=CHECK_UNITS.get(c.code) if numbers else None, details=details)


def failed(model: GeometryModel, severity: str = "fail") -> list[GateCheck]:
    return [c for c in model.gate.checks if c.severity == severity and not c.passed]


def assumed(model: GeometryModel) -> list[str]:
    """What the import took for granted about this part: its unit, or a check that did not finish. A clause for each."""
    out = []
    for c in model.gate.checks:
        if c.code in ASSUMED and not c.passed:
            why = c.message.split("did not finish: ")[-1] if "did not finish: " in c.message else c.message
            out.append(ASSUMED[c.code].format(unit=model.length_unit, size=size_text(model), why=clip(why, 200).rstrip(".")))
    return list(dict.fromkeys(out))


def verdict_text(model: GeometryModel, looser: Sequence[str] = ()) -> str:
    """The outcome of the geometry check in a few sentences, the decision first, then what was assumed. ``looser``: limits set looser than the default."""
    bad, warnings = failed(model), failed(model, "warn")
    more = "".join(f" {a[:1].upper()}{a[1:]}." for a in assumed(model))
    if not model.gate.passed:
        codes = ", ".join(dict.fromkeys(c.code for c in bad)) or "see the checks"
        return f"FAILED: do not mesh or simulate this model. {counted(len(bad), 'blocking check')} failed: {codes}.{more}"
    if looser:
        text = f"PASSED, but only against limits looser than the default: {', '.join(looser)}. Tell the owner.{more}"
    elif more:
        text = f"PASSED, but{more[:2].lower()}{more[2:]} Tell the owner."
    else:
        text = "PASSED: the geometry check found nothing that blocks meshing or simulation."
    return text + (f" {counted(len(warnings), 'warning')} to read: {', '.join(dict.fromkeys(c.code for c in warnings))}." if warnings else "")


def is_looser(name: str, value: Any) -> bool:
    """Whether this value of a limit lets more through than the engine's default does."""
    default = GATE_DEFAULTS[name]
    if value == default:
        return False
    if name == "unchecked_severity":
        value, default = _SEVERITY_RANK.get(value, 0), _SEVERITY_RANK[default]
    way = LOOSER[name]
    return way == "other" or (value < default if way == "lower" else value > default)


def limits_text(gate: Mapping[str, Any]) -> dict[str, str]:
    """Each limit of the geometry check that differs from the engine's default: its name -> value, default and which way."""
    return {k: f"{gate[k]} (default {d}; {'looser' if is_looser(k, gate[k]) else 'stricter'})" for k, d in GATE_DEFAULTS.items() if k in gate and gate[k] != d}


def changed_limits(stored: StoredGeometry) -> dict[str, str]:
    """Limits of the geometry check that this import set differently from the engine's defaults, in words."""
    return limits_text(stored.options.get("gate") or {})


def looser_limits(gate: Mapping[str, Any]) -> list[str]:
    """Names of the limits that are looser than the engine's default."""
    return [k for k in GATE_DEFAULTS if k in gate and is_looser(k, gate[k])]


class HealingChange(BaseModel):
    operation: str = Field(description="Short name of the change, e.g. sew. geometry.accept_healing takes these names.")
    message: str = Field(description="What changes, where and by how much.")
    faces: str = Field(description="Face ids involved, as ranges.")
    largest_move: float | None = Field(description="How far a surface or edge moves at most, m; null when it cannot be given as a distance.")
    within_tolerance: bool = Field(description="False: larger than the allowed movement, so it needs the owner's approval.")
    applied: bool = Field(description="False: only proposed, the stored geometry does not have it.")


class Healing(BaseModel):
    """What automatic repair did to the geometry, or would do."""

    mode: str | None = Field(description="never, report or apply, as asked for at the import.")
    state: Literal["not_asked", "not_needed", "nothing_to_change", "proposed", "applied"] = Field(
        description="not_needed: the part passes the geometry check as it is, so repair was not run. nothing_to_change: it ran and found nothing.")
    changes: list[HealingChange] = Field(description="Also lists what the STEP reader itself had to repair (operation reader_...).")
    n_changes: int = Field(description="All changes, also those left out of 'changes'.")
    needs_owner_approval: bool = Field(description="True: a proposed change is larger than the allowed movement, or the changes alter the volume by more than 1 %.")
    volume_before: float | None = Field(description="Volume of the part as it was read, m^3; null when there is no change, or no closed body to measure.")
    volume_after: float | None = Field(description=(
        "Volume with the changes, m^3. A clear difference means that the part was damaged or that the repair made another part: only the CAD system can tell which."))
    check_would_pass: bool | None = Field(description="Whether the geometry check would pass with the proposed changes; null when not worked out.")
    next_step: str | None = Field(description="What to do about it.")


def is_proposed(r: HealingRecord) -> bool:
    return not r.applied or r.operation.startswith(PROPOSED_PREFIX)


def proposed_changes(model: GeometryModel) -> list[HealingRecord]:
    return [r for r in model.healing if is_proposed(r)]


def operation_name(r: HealingRecord) -> str:
    return r.operation.removeprefix(PROPOSED_PREFIX)


def healing_summary(stored: StoredGeometry, *, room: int) -> Healing:
    model = stored.model
    mode, record = stored.options.get("heal"), stored.import_log.get("healing") or {}
    rows = [HealingChange(operation=operation_name(r), message=clip(r.message.removeprefix(PROPOSED_WORDS), MESSAGE_CHARS), faces=ranges(r.where),
                          largest_move=js(r.max_deviation), within_tolerance=r.within_tolerance, applied=not is_proposed(r)) for r in model.healing]
    proposed = proposed_changes(model)
    healed = [r for r in model.healing if not is_proposed(r) and not r.operation.startswith(READER_PREFIX)]
    looked = mode in ("report", "apply")
    state = "proposed" if proposed else "applied" if healed else "not_asked" if not looked else "nothing_to_change" if record.get("ran", True) else "not_needed"
    would_pass = (record.get("gate_after_healing") or {}).get("passed") if proposed else None
    volumes = next((c.details for c in model.gate.checks if c.code.startswith("healing") and "volume_after_m3" in c.details), {})
    moved = any(not r.within_tolerance for r in proposed)
    other_volume = bool(proposed or healed) and not _volume_kept(volumes)
    return Healing(mode=mode, state=state, volume_before=sized(volumes.get("volume_before_m3")), volume_after=sized(volumes.get("volume_after_m3")),
                   changes=fit(rows, room) if rows else [], n_changes=len(rows), needs_owner_approval=bool(proposed) and (moved or other_volume),
                   check_would_pass=would_pass, next_step=_next_step(stored, state, moved, would_pass, other_volume))


def _volume_kept(details: Mapping[str, Any]) -> bool:
    """Whether the changes leave the volume within the limit; a record from before that rule holds only the two volumes."""
    if "volume_within_limit" in details:
        return bool(details["volume_within_limit"])
    before, after = details.get("volume_before_m3"), details.get("volume_after_m3")
    return before is None or (after is not None and abs(after - before) <= VOLUME_CHANGE_NEEDS_APPROVAL_REL * abs(before))


def _next_step(stored: StoredGeometry, state: str, moved: bool, would_pass: bool | None, other_volume: bool = False) -> str | None:
    """``moved``: a proposed change moves more than allowed. ``other_volume``: the changes alter the volume by more than the limit."""
    ok = stored.model.gate.passed
    volume = f"the volume by more than {VOLUME_CHANGE_NEEDS_APPROVAL_REL:.0%}"
    if state == "proposed":
        if ok:
            return "The part passes the check as it is, so these changes are optional." + (" With them it would fail: leave them." if would_pass is False else "")
        if would_pass is False:
            return "The check would fail even with these changes: repair the part in CAD and export it again."
        if moved or other_volume:
            unknown = "" if would_pass else " geometry.import with heal='report' and otherwise the same options says whether the check would then pass."
            reason = "At least one change is larger than the allowed movement" + (f", and they alter {volume}" if other_volume else "") if moved else f"The changes move no surface too far, but they alter {volume}"
            compare = " Compare volume_after with the CAD system: a repair can also make another part." if other_volume else ""
            return (f"{reason}. Show the changes to the owner; only when the owner agrees, "
                    f"run geometry.accept_healing with their operation names.{compare}{unknown}")
        return "All changes are within the allowed movement and keep the volume: geometry.import with heal='apply' makes them, or geometry.accept_healing for this geometry."
    if state == "applied" and other_volume:
        return f"The repair changed {volume}: compare the volume with the CAD system before anything is computed."
    if ok:
        return None
    codes = {c.code for c in failed(stored.model)}
    sewn = (stored.options.get("heal_options") or {}).get("sew")
    if codes & {"free_edge", "not_closed", "no_solid"} and not sewn:
        return "Repair the part in CAD. If only hairline gaps are open, geometry.import with heal='report' and sew=true shows whether closing them would help."
    if state == "not_asked":
        return "Repair the part in CAD, or run geometry.import with heal='report' to see what automatic repair would change."
    return "Automatic repair does not solve this: repair the part in CAD and export it again."


def verdict_fields(stored: StoredGeometry) -> dict[str, Any]:
    """The first fields of every answer that describes a whole geometry."""
    model = stored.model
    looser = looser_limits(stored.options.get("gate") or {})
    return {"may_simulate": model.gate.passed, "verdict": verdict_text(model, looser), "geometry_id": model.id, "name": model.name}


def gate_notes(stored: StoredGeometry) -> list[str]:
    """What an answer about part of a geometry (its faces, a picture) must say about the check of the whole."""
    if not stored.model.gate.passed:
        return ["this part failed the geometry check and must not be simulated; geometry.gate says why"]
    looser = looser_limits(stored.options.get("gate") or {})
    return [f"this part passed the geometry check only against limits looser than the default: {', '.join(looser)}"] if looser else []


def part_notes(stored: StoredGeometry) -> list[str]:
    """``gate_notes``, and what the import assumed about the part (its unit, a check that did not finish)."""
    return [*gate_notes(stored), *assumed(stored.model)]
