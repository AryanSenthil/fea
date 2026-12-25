"""Geometry commands: bring a STEP file in, say whether it may be simulated, list its bodies and faces, show them.

The geometry check comes first: every answer about a whole geometry starts with ``may_simulate`` and a verdict in
words. A part that fails the check is a normal answer, not an error. Healing beyond the allowed movement happens in
one place only, ``geometry.accept_healing``.

Short commands read the stored record and load no CAD library. The jobs (import, accept_healing, render,
highlight) run in a worker process and import OpenCascade and VTK inside the handler; Gmsh is never loaded here,
because it must not share a process with OpenCascade.
"""

from __future__ import annotations

import json
import logging
import re
import threading
from collections.abc import Iterable
from pathlib import Path
from typing import Any, Literal, get_args

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from fea.commands._geometryio import (
    FACE_ID_DOC,
    GATE_DEFAULTS,
    JOB_LIST_CHARS,
    LIST_CHARS,
    RECORD_NAME,
    BodyRow,
    CheckRow,
    FaceRow,
    Healing,
    HoleGroup,
    StoredGeometry,
    SurfaceCount,
    body_rows,
    changed_limits,
    check_row,
    clip,
    compare_text,
    counted,
    face_rows,
    failed,
    find_folder,
    fit,
    healing_summary,
    hole_groups,
    is_proposed,
    limits_text,
    looser_limits,
    mass_text,
    metres,
    named_faces,
    open_geometry,
    operation_name,
    part_notes,
    pick_faces,
    proposed_changes,
    ranges,
    record_folders,
    remove_folders,
    rule_text,
    size_text,
    sized,
    suggested_rules,
    surface_counts,
    verdict_fields,
    volume_of_bodies,
    volume_text,
)
from fea.commands._resultio import Args, js, listed
from fea.core.errors import FeaError, GeometryError, InputError, NotFoundError, ToolMissingError
from fea.core.geometry import FaceSelector, GeometryModel, HealingRecord, SurfaceType
from fea.core.units import Length, Time
from fea.core.workspace import Workspace, content_id
from fea.engine.registry import Context, ImageOutput, command

log = logging.getLogger(__name__)

# ------------------------------------------------------------ named constants (the owner may change them)
#: Most entries one call returns; an answer also stops earlier when it gets too long for an MCP client.
LIST_MAX = 200
#: Rows and groups ``geometry.info`` lists before it refers to geometry.bodies and geometry.faces.
INFO_BODIES, INFO_GROUPS, INFO_NAMES = 10, 20, 40
#: Characters for each part of an answer about a whole geometry, so that a badly broken large part still fits.
FAILED_CHARS, WARNING_CHARS, HEALING_CHARS, INFO_CHARS = 4_000, 2_000, 3_500, 2_500
#: Faces numbered in one picture. More numbers than this cover the part, and placing them takes minutes.
MAX_LABELS = 40
MAX_LABELS_LIMIT = 150
#: Faces listed by name and description beside a single view; and under a highlight, where two lines fit.
PANEL_FACES, NOTE_FACES = 25, 3
#: Rows of face data returned with a highlight.
HIGHLIGHT_ROWS = 20
#: Picture sizes in pixels. A sheet holds four views.
PICTURE_SIZE, SHEET_SIZE = (1280, 960), (1600, 1200)
MIN_PIXELS, MAX_PIXELS = 320, 4096
#: A repeated healing may differ from the approved proposal by this fraction (rounding).
APPROVED_SLACK_REL = 1e-6

RENDERS_DIR = "renders"
_DRAW_LOCK = threading.Lock()  # jobs have a process each; this is for the in-process engine, which runs them in threads
METRES_PER_UNIT = {"mm": 1e-3, "cm": 1e-2, "m": 1.0, "inch": 0.0254, "any": None}

View = Literal["iso", "iso_back", "iso_below", "iso_below_back", "iso_left", "iso_right_back", "iso_opposite", "iso_below_front",
               "front", "back", "right", "left", "top", "bottom"]
VIEW_DOC = ("Where the camera stands. From above: iso (+x, -y), iso_back (-x, +y), iso_left (-x, -y), iso_right_back (+x, +y). From below: "
            "iso_below (-x, -y), iso_below_back (+x, +y), iso_opposite (-x, +y), iso_below_front (+x, -y). Straight on: front (-y), back (+y), "
            "right (+x), left (-x), top (+z), bottom (-z).")
SELECT_DOC = (
    "Rule that picks faces, one object; loads, supports, contacts and mesh refinements take the same rules. Examples: "
    "{'by': 'id', 'ids': [3, 7]}; {'by': 'name', 'names': ['load_face']}; {'by': 'extreme', 'direction': [0, 0, 1]} for the outermost flat face "
    "on the +z side; {'by': 'plane', 'normal': [0, 0, 1], 'offset': '12 mm'}; {'by': 'cylinder', 'radius': '3 mm', 'holes_only': true}; "
    "{'by': 'box', 'min': [0, 0, 0], 'max': ['10 mm', '10 mm', '5 mm']}; {'by': 'nearest', 'point': ['10 mm', 0, '5 mm']}. "
    "A name can carry 'rule', one of the rules by geometry: when that picks other faces, the name is refused.")
FACE_RULES_DOC = (
    "What each face name of the file must be, by geometry: name -> rule, e.g. {'load_face': {'by': 'extreme', 'direction': [0, 0, 1]}}. A name that is "
    "missing, or is on other faces than its rule picks, fails the check: in a changed design a name can sit on another face, and a load would follow it. "
    "The rules are those of 'select', without 'id' and 'name'.")
EXPECT_DOC = "How many faces the rule must pick. Another number is an error, so a missing bolt hole does not go unnoticed."


class GeometryArgs(Args):
    geometry_id: str = Field(description="Geometry id, e.g. 'geo_3f9a1c2b7d4e'. geometry.list shows the stored ones.")


# ---------------------------------------------------------------------------------------- what an import says
class GeometrySummary(BaseModel):
    """What an import produced. The verdict of the geometry check comes first."""

    may_simulate: bool = Field(description="False: the geometry check failed, so this model must not be meshed or simulated.")
    verdict: str = Field(description="The outcome of the geometry check in words. Tell the owner this first.")
    geometry_id: str = Field(description="Pass this to the other geometry, mesh and study commands.")
    name: str
    failed_checks: list[CheckRow] = Field(description="Checks that block simulation, each with the reason. geometry.gate has the full report.")
    warnings: list[CheckRow] = Field(description="Checks that do not block but should be read.")
    length_unit: str = Field(description="Length unit of the STEP file. Every number here is in SI units all the same.")
    unit_scale_to_m: float = Field(description="Metres per length unit of the file.")
    size_text: str = Field(description="Bounding box x, y, z in the unit of the file. Compare it with the real part: a wrong unit shows here.")
    bbox_min: list[float | None] = Field(description="Smallest x, y, z, m.")
    bbox_max: list[float | None] = Field(description="Largest x, y, z, m.")
    volume: float | None = Field(description="Volume of all bodies, m^3; null when no body is closed.")
    volume_text: str = Field(description="The same in cm^3, mm^3 or m^3, and in cubic inches for a part in inches.")
    mass_text: str = Field(description="Mass for each unit of density: multiply it by the density of the material.")
    compare_with_cad: str = Field(description="One line to pass on to the owner: size, volume and mass to hold against the CAD system.")
    n_bodies: int = Field(description="Solid bodies.")
    n_faces: int
    surface_types: list[SurfaceCount]
    healing: Healing
    changed_limits: dict[str, str] = Field(description="Limits of the geometry check that were set differently from the default for this import.")


def _checks_shown(model: GeometryModel) -> tuple[list[CheckRow], list[CheckRow]]:
    """Failed checks and warnings, as many as fit; the verdict names all of them."""
    return tuple(fit([check_row(c) for c in failed(model, s)], room) for s, room in (("fail", FAILED_CHARS), ("warn", WARNING_CHARS)))  # type: ignore[return-value]


def _summary(stored: StoredGeometry) -> dict[str, Any]:
    m = stored.shown
    blocking, warnings = _checks_shown(m)
    return {
        **verdict_fields(stored), "failed_checks": blocking, "warnings": warnings,
        "length_unit": m.length_unit, "unit_scale_to_m": m.unit_scale_to_m, "size_text": size_text(m), "bbox_min": metres(m.bbox[:3]),
        "bbox_max": metres(m.bbox[3:]), "volume": volume_of_bodies(m), "volume_text": volume_text(m), "mass_text": mass_text(m), "compare_with_cad": compare_text(m), "n_bodies": len(m.bodies), "n_faces": len(m.faces), "surface_types": surface_counts(m.faces),
        "healing": healing_summary(stored, room=HEALING_CHARS), "changed_limits": changed_limits(stored)}


# -------------------------------------------------------------------------------------------- import
class GateLimits(Args):
    """Limits of the geometry check. Leave out what should stay at its default."""

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)  # a limit that is not a number would let everything pass

    min_size: Length | None = Field(None, gt=0, description="Smallest plausible size of the model across its diagonal (m, or text such as '0.5 mm'). Default 1 mm.")
    max_size: Length | None = Field(None, gt=0, description="Largest plausible size (m, or text such as '80 m'). Default 50 m.")
    expected_unit: Literal["mm", "cm", "m", "inch", "any"] | None = Field(None, description="Length unit the file should have; another one gives a warning. Default mm.")
    tolerance_fail_rel: float | None = Field(None, gt=0, le=1, description="Fail when a CAD tolerance is larger than this fraction of the model size. Default 0.001.")
    tiny_edge_rel: float | None = Field(None, ge=0, le=1, description="Fail when an edge is shorter than this fraction of the model size. Default 1e-5.")
    sliver_face_rel: float | None = Field(None, ge=0, le=1, description="Fail when a face is narrower than this fraction of the model size. Default 1e-5.")
    face_area_mismatch_rel: float | None = Field(None, gt=0, description="Fail when the triangles of a face miss its exact area by more than this fraction. Default 0.3.")
    check_self_intersection: bool | None = Field(None, description="Look for bodies that cross themselves. Slow above some hundred faces. Default true.")
    self_intersection_time_limit: Time | None = Field(None, gt=0, description="Stop that check after this time (s, or text such as '5 min'). Default 60 s.")
    check_overlap: bool | None = Field(None, description="Look for bodies that overlap. Default true.")
    overlap_time_limit: Time | None = Field(None, gt=0, description="Stop that check after this time (s, or text such as '5 min'). Default 60 s.")
    unchecked: Literal["warn", "fail"] | None = Field(None, description="What a check counts as when it hits its time limit. Default warn.")

    @model_validator(mode="after")
    def _a_size_can_pass(self):
        """A smallest size above the largest lets no model pass: it ended as FAILED scale_suspect, which reads as a fault of the file."""
        low, high = (GATE_DEFAULTS[name] if given is None else given for name, given in (("min_size_m", self.min_size), ("max_size_m", self.max_size)))
        if low > high:
            said = [f"{name} {value:g} m" + (" (the default)" if given is None else "") for name, value, given in (("min_size", low, self.min_size), ("max_size", high, self.max_size))]
            raise ValueError(f"{said[0]} is above {said[1]}: no model can pass these limits. Give both so that min_size is the smaller one")
        return self

    def engine_options(self) -> dict[str, Any]:
        """The same limits under the names of ``fea.geometry.gate.GateOptions``; only those that were given."""
        names = {"min_size": "min_size_m", "max_size": "max_size_m", "self_intersection_time_limit": "self_intersection_time_limit_s",
                 "overlap_time_limit": "overlap_time_limit_s", "unchecked": "unchecked_severity"}
        given = self.model_dump(exclude_none=True)
        out = {names.get(k, k): v for k, v in given.items() if k != "expected_unit"}
        if self.expected_unit is not None:
            out["expected_unit_scale_to_m"] = METRES_PER_UNIT[self.expected_unit]
        return out


class ImportArgs(Args):
    path: str = Field(min_length=1, description="Full path of the STEP file (.step or .stp) on the engine's machine, e.g. 'C:\\parts\\bracket.step'.")
    name: str | None = Field(None, min_length=1, max_length=120, description=(
        "Name to show for the part. Default: the file name. A file that was imported before keeps the name it is stored under, and the answer says so, unless rename=true."))
    rename: bool = Field(False, description=(
        "True: when this file is stored already, give the stored part the 'name' given here; its meshes, studies and results then show the new name."))
    expect_bodies: int | None = Field(None, ge=1, description="How many solid bodies the file should hold. Another number fails the check. Give it whenever it is known.")
    heal: Literal["never", "report", "apply"] = Field("report", description=(
        "Automatic repair. report: work out what it would change, and change nothing. apply: also make the changes when they move nothing by more than "
        "1 µm and alter the volume by no more than 1 %; others still wait for geometry.accept_healing. never: do not look."))
    sew: bool = Field(False, description="Let the repair close gaps between faces. Only for parts with open edges (check free_edge).")
    sew_tolerance: Length | None = Field(None, gt=0, description="Widest gap that 'sew' closes: a number in m, or text such as '0.02 mm'. Default 10 µm.")
    limits: GateLimits | None = Field(None, description=(
        "Other limits for the geometry check. One that lets a worse model through than the default does needs owner_approved_limits=true. "
        "Every answer about the geometry names the changed limits."))
    face_rules: dict[str, FaceSelector] | None = Field(None, description=FACE_RULES_DOC)
    owner_approved_limits: bool = Field(False, description=(
        "True only when the owner has seen which limits are looser than the default and said yes. Never set it on your own judgement. "
        "Looser: a wider size range, any expected_unit but mm, a larger tolerance_fail_rel or face_area_mismatch_rel, a smaller tiny_edge_rel or "
        "sliver_face_rel, a check switched off, a shorter time limit."))
    repair_even_if_passed: bool = Field(False, description=(
        "Look for repairs also when the part passes the geometry check. By default a part that passes is left alone."))

    @field_validator("path")
    @classmethod
    def _full_path(cls, value: str) -> str:
        if not Path(value).is_absolute():
            raise ValueError(f"'{value}' is not a full path; the engine has its own working folder, so write it like 'C:\\parts\\bracket.step'")
        return value

    @model_validator(mode="after")
    def _sewing(self):
        if (self.sew or self.sew_tolerance is not None) and self.heal == "never":
            raise ValueError("'sew' and 'sew_tolerance' need heal='report' or 'apply'")
        if self.sew_tolerance is not None and not self.sew:
            raise ValueError("'sew_tolerance' needs sew=true")
        if self.repair_even_if_passed and self.heal == "never":
            raise ValueError("'repair_even_if_passed' needs heal='report' or 'apply'")
        if self.rename and self.name is None:
            raise ValueError("'rename' needs the new 'name'")
        for name, rule in (self.face_rules or {}).items():
            if rule.by in ("id", "name"):
                raise ValueError(f"the rule for the face name '{name}' goes by '{rule.by}', which cannot vouch for a name: use plane, extreme, cylinder, box or nearest")
        return self


class ImportOutput(GeometrySummary):
    reused: bool = Field(description="True: this file was imported with the same options before, and the stored geometry is returned.")
    seconds: float | None = Field(description="Time the import took when it was made, s.")
    notes: list[str]


@command("geometry.import", summary="Import a STEP file and check it: says first whether the part may be simulated, and why not.",
         input=ImportArgs, output=ImportOutput, long_running=True, read_only=False, destructive=False, idempotent=True, tags=("geometry",))
def import_geometry(ctx: Context, args: ImportArgs) -> ImportOutput:
    """The first step of every study. A job: under a second for a small part, some 10 s for 500 faces. When may_simulate is
    false the job has still succeeded: tell the owner why the part is broken, and do not mesh or simulate it. The same file
    with the same options gives the same geometry_id. Next: geometry.info, geometry.faces and geometry.render."""
    gate = args.limits.engine_options() if args.limits else {}
    looser = limits_text({k: gate[k] for k in looser_limits(gate)})
    if looser and not args.owner_approved_limits:
        raise InputError(f"these limits of the geometry check are looser than the default and need the owner's approval: {_pairs(looser)}", code="approval_required",
                         hint="ask the owner; only after a yes give owner_approved_limits=true. Or leave the limits out and see what the check says")
    options: dict[str, Any] = {"sew": args.sew, "even_if_gate_passes": args.repair_even_if_passed}
    if args.sew_tolerance is not None:
        options["sew_tolerance"] = args.sew_tolerance
    stored, reused, was = _run_import(ctx, Path(args.path), name=args.name, expect_bodies=args.expect_bodies, heal=args.heal,
                                      gate=gate, healing=options, rename=args.rename, face_rules=args.face_rules)
    if args.sew_tolerance is not None:
        _check_sew_tolerance(stored, args.sew_tolerance, reused)
    if looser:
        log.info("geometry %s was checked against looser limits, approved: %s", stored.model.id, _pairs(looser))
    notes = _import_notes(stored)
    if args.name is not None and was is not None and was != args.name:  # the part is stored already, under another name
        if args.rename:
            notes.insert(0, f"the stored part was renamed from '{clip(was, 120)}' to '{args.name}': every answer about it and about its meshes, studies and results now shows the new name")
        else:
            notes.insert(0, f"this file was imported before and is stored as '{clip(was, 120)}': the name '{args.name}' given now was not used. "
                            "rename=true gives the stored part that name, in every answer about it and about what was made from it")
    return ImportOutput(**_summary(stored), reused=reused, seconds=_seconds(stored), notes=notes)


def _check_sew_tolerance(stored: StoredGeometry, tolerance: float, reused: bool) -> None:
    """Refuse a widest gap to close that is not smaller than the part: closing such a 'gap' joins the part with itself.
    The size of the part is known only once the file is read, so what this import stored is taken away again."""
    box = stored.model.bbox
    across = sum((box[i + 3] - box[i]) ** 2 for i in range(3)) ** 0.5
    if tolerance < across:
        return
    if not reused:
        remove_folders([stored.folder])
    raise InputError(f"sew_tolerance {tolerance:g} m is not smaller than the part, which is {across:.4g} m across ({size_text(stored.model)}): "
                     "it is the widest gap between faces that sewing closes, and a gap as wide as the part is the part",
                     code="sew_tolerance_too_large", hint="nothing was kept; give the width of the gaps to close, for example '0.02 mm' (default 10 µm); geometry.gate names the open edges")


def _pairs(texts: dict[str, str]) -> str:
    return "; ".join(f"{k} = {v}" for k, v in texts.items())


def _run_import(ctx: Context, path: Path, *, name: str | None, expect_bodies: int | None, heal: str, gate: dict[str, Any],
                healing: dict[str, Any], rename: bool = True, face_rules: dict[str, Any] | None = None) -> tuple[StoredGeometry, bool, str | None]:
    """``import_step`` with progress; also says whether the geometry was there already, and the name it was stored under.

    ``rename``: whether a geometry that is stored already takes the ``name`` given; without it the stored name stays."""
    ctx.check_cancelled()
    if not path.is_file():
        raise NotFoundError(f"no file at {path}", code="file_not_found", hint="check the path; it must be on the machine the engine runs on")
    ctx.progress(0.0, "loading the CAD library")
    from fea.core.workspace import file_sha256
    from fea.geometry.gate import GateOptions
    from fea.geometry.heal import HealOptions
    from fea.geometry.store import geometry_id, import_step

    options: dict[str, Any] = {"expect_bodies": expect_bodies, "heal": heal, "gate_options": GateOptions(**gate), "heal_options": HealOptions(**healing),
                               "face_rules": face_rules}
    folder = ctx.workspace.geometry_dir(geometry_id(file_sha256(path), **options))
    reused = (folder / RECORD_NAME).is_file()
    was = None
    if reused:
        try:
            was = open_geometry(ctx.workspace, folder.name).model.name
        except FeaError:  # a record that cannot be read is made again, under the name given
            was = None
    ctx.check_cancelled()
    ctx.progress(0.1, f"reading and checking {path.name}")
    model = import_step(path, ctx.workspace, name=name if rename or was is None else None, **options)
    ctx.progress(1.0, "passed the geometry check" if model.gate.passed else "failed the geometry check")
    return open_geometry(ctx.workspace, model.id), reused, was


def _seconds(stored: StoredGeometry) -> float | None:
    return js((stored.import_log.get("seconds") or {}).get("total"))


def _import_notes(stored: StoredGeometry) -> list[str]:
    m = stored.model
    notes = []
    shown, problems = sum(len(rows) for rows in _checks_shown(m)), len(failed(m)) + len(failed(m, "warn"))
    if shown < problems:
        notes.append(f"{shown} of {problems} failed checks and warnings are listed; geometry.gate has the full report")
    if stored.options.get("expect_bodies") is None and len(m.bodies) > 1:
        notes.append(f"the file holds {len(m.bodies)} solid bodies and no number was given to compare with (expect_bodies); ask whether that is right")
    if not any(f.name for f in m.faces) and m.faces:
        notes.append("the file gives no face names, so pick faces by a rule or an id")
    if m.length_unit != "mm":
        notes.append(f"the file is in {m.length_unit}, not mm: check that the size ({size_text(m)}) is that of the real part")
    return notes


# ------------------------------------------------------------------------------------ accept_healing
class AcceptArgs(GeometryArgs):
    operations: list[str] = Field(min_length=1, description=(
        "The operations the owner agreed to: every 'operation' under healing.changes that is not applied yet, e.g. ['sew', 'raise_tolerance']. "
        "Healing is done as a whole, so the list must be complete."))
    owner_approved: bool = Field(description="True only when the owner has seen these changes and said yes. Never set it on your own judgement.")


class AcceptOutput(ImportOutput):
    replaces: str = Field(description="The geometry the changes were proposed for. It is kept as it was.")
    renumbered_faces: dict[str, str] = Field(description="Faces with another id in the new geometry: old id -> new ids, '' when the face is gone.")


@command("geometry.accept_healing", summary="Apply proposed repairs the owner has approved: names each change and stores a new geometry.",
         input=AcceptArgs, output=AcceptOutput, long_running=True, read_only=False, destructive=True, idempotent=True, tags=("geometry",))
def accept_healing(ctx: Context, args: AcceptArgs) -> AcceptOutput:
    """The only way to apply a repair that moves the geometry by more than the allowed amount or alters its volume by more
    than 1 %, because that is an assumption about the part. Show the owner healing.changes from geometry.import or geometry.gate first. The STEP file is imported
    again with these repairs into a new geometry_id and checked again; the old geometry stays. Pick faces again on the new
    one: their ids can differ.

    Nothing is deleted, yet the command is flagged destructive: it changes the part that gets simulated, and the engine
    cannot check ``owner_approved``, so a client should ask the owner before it runs."""
    stored = open_geometry(ctx.workspace, args.geometry_id)
    proposed = proposed_changes(stored.model)
    if not proposed:
        raise InputError(f"geometry '{args.geometry_id}' has no proposed repair to accept", code="no_healing_proposed", hint=_why_no_proposal(stored))
    names = sorted({operation_name(r) for r in proposed})
    about = healing_summary(stored, room=HEALING_CHARS)
    changes = "; ".join(_change_text(r) for r in proposed) + _volume_text(about)
    if set(args.operations) != set(names):
        raise InputError(f"the approval does not match the proposal: it names {listed(sorted(set(args.operations)))}, the proposal is {listed(names)}",
                         code="approval_mismatch", hint=clip(f"show the owner all of these changes and name every operation: {changes}", 1500))
    if not args.owner_approved:
        raise InputError("these repairs need the owner's approval", code="approval_required", hint=clip(f"ask the owner about these changes: {changes}", 1500))

    options = stored.options
    healing = {k: v for k, v in (options.get("heal_options") or {}).items() if k not in ("unit_scale_to_m", "approved_beyond_tolerance")}
    healing["approved_beyond_tolerance"] = about.needs_owner_approval
    log.info("healing of geometry %s approved: %s", args.geometry_id, ", ".join(names))
    healed, reused, _ = _run_import(ctx, _source(stored), name=stored.model.name, expect_bodies=options.get("expect_bodies"), heal="apply",
                                    gate=dict(options.get("gate") or {}), healing=healing, face_rules=options.get("face_rules"))
    _check_as_approved(healed, proposed, reused)
    moved = (healed.import_log.get("healing") or {}).get("face_map") or {}
    renumbered = {old: ranges(new) for old, new in sorted(moved.items(), key=lambda kv: int(kv[0]))}
    notes = _import_notes(healed)
    if len(renumbered) > LIST_MAX:
        notes.append(f"{len(renumbered)} faces have another id; the first {LIST_MAX} are listed")
    if renumbered:
        notes.append(f"face ids chosen on {args.geometry_id} are not valid here: pick faces again on {healed.model.id}")
    return AcceptOutput(**_summary(healed), reused=reused, seconds=_seconds(healed), notes=notes, replaces=args.geometry_id,
                        renumbered_faces=dict(list(renumbered.items())[:LIST_MAX]))


def _change_text(r: HealingRecord) -> str:
    move = "movement not known" if r.max_deviation is None else f"moves up to {r.max_deviation * 1e6:.3g} µm" if r.max_deviation else "moves nothing"
    return f"{operation_name(r)} ({move}, faces {ranges(r.where, 200) or 'none named'})"


def _volume_text(h: Healing) -> str:
    if h.volume_after is None:
        return "" if h.volume_before is None else f". The volume goes from {h.volume_before:.4g} m^3 to none: no closed body is left"
    return f". The volume {'would be' if h.volume_before is None else f'goes from {h.volume_before:.4g} m^3 to'} {h.volume_after:.4g} m^3"


def _why_no_proposal(stored: StoredGeometry) -> str:
    if stored.options.get("heal") == "never":
        return "it was imported with heal='never'; run geometry.import with heal='report' to see what repair would change"
    if any(not is_proposed(r) for r in stored.model.healing):
        return "its repairs are applied already; geometry.gate lists them"
    if stored.model.gate.passed:
        return "it passes the geometry check as it is, so it needs no repair"
    return "repair found nothing to change; a part that fails the check must be repaired in CAD"


def _source(stored: StoredGeometry) -> Path:
    """The STEP file the geometry came from: the original while it is unchanged, else the copy in the workspace."""
    from fea.core.workspace import file_sha256

    original, copy = Path(stored.model.source_path), stored.folder / "source.step"
    try:
        if original.is_file() and file_sha256(original) == stored.model.source_sha256:
            return original
    except OSError as exc:
        log.info("using the stored copy of %s: %s", original, exc)
    if not copy.is_file():
        raise NotFoundError(f"the STEP file of geometry '{stored.model.id}' is gone", code="file_not_found", hint="import the STEP file again with geometry.import")
    return copy


def _check_as_approved(healed: StoredGeometry, proposed: list[HealingRecord], reused: bool) -> None:
    """The repairs made must be the ones that were shown to the owner; anything else is not kept."""
    sizes = [r.max_deviation for r in proposed]
    allowed = None if None in sizes else max(sizes) * (1 + APPROVED_SLACK_REL)
    asked, known = {operation_name(r) for r in proposed}, {(r.operation, r.message) for r in proposed}
    extra = []
    for r in healed.model.healing:
        if is_proposed(r) or r.operation.startswith("reader_") or (r.operation, r.message) in known:
            continue
        if r.operation not in asked or (allowed is not None and (r.max_deviation is None or r.max_deviation > allowed)):
            extra.append(_change_text(r))
    if extra:
        if not reused:
            remove_folders([healed.folder])
        raise GeometryError(f"the repair differs from what was approved: {'; '.join(extra)}", code="healing_differs",
                            hint="nothing was kept; run geometry.import with heal='report' again and show the owner the new proposal")


# ---------------------------------------------------------------------------------------------- list
class ListArgs(Args):
    limit: int = Field(40, ge=1, le=LIST_MAX, description="Most geometries to return, newest first.")
    offset: int = Field(0, ge=0, description="Skip this many; the answer's next_offset continues a list that was cut.")


class ListEntry(BaseModel):
    geometry_id: str
    name: str
    may_simulate: bool = Field(description="False: it failed the geometry check and must not be simulated.")
    failed_checks: list[str] = Field(description="Codes of the checks that failed.")
    looser_limits: list[str] = Field(description="Limits of the geometry check that were looser than the default for this import, with the owner's approval.")
    created: str = Field(description="When it was imported, ISO 8601, UTC.")
    source_file: str = Field(description="File name of the STEP file it came from.")
    size_text: str = Field(description="Bounding box x, y, z in the unit of the file.")
    n_bodies: int
    n_faces: int
    healed: bool = Field(description="True: automatic repairs were applied to it.")


class ListOutput(BaseModel):
    total: int = Field(description="Geometries in the workspace.")
    next_offset: int | None = Field(description="Give this as 'offset' to get the rest; null when the list is complete.")
    geometries: list[ListEntry]
    notes: list[str]


@command("geometry.list", summary="List the imported geometries, newest first, each with the verdict of its geometry check.",
         input=ListArgs, output=ListOutput, tags=("geometry",))
def list_geometries(ctx: Context, args: ListArgs) -> ListOutput:
    """Start here to find a geometry_id. The same STEP file can be listed more than once, when it was imported with
    different options or after a repair."""
    folders = record_folders(ctx.workspace)
    rows, damaged = [], []
    for folder in folders[args.offset: args.offset + args.limit]:
        try:
            stored = open_geometry(ctx.workspace, folder.name)
        except FeaError as exc:  # damaged, or deleted since it was listed
            damaged.append(f"{folder.name} is left out: {exc.message}")
            continue
        m = stored.model
        rows.append(ListEntry(
            geometry_id=m.id, name=m.name, may_simulate=m.gate.passed, failed_checks=list(dict.fromkeys(c.code for c in failed(m))),
            looser_limits=looser_limits(stored.options.get("gate") or {}), created=stored.created,
            source_file=Path(m.source_path).name, size_text=size_text(m), n_bodies=len(m.bodies), n_faces=len(m.faces),
            healed=any(not is_proposed(r) and not r.operation.startswith("reader_") for r in m.healing)))
    shown = fit(rows, LIST_CHARS)
    end = min(args.offset + args.limit, len(folders))
    if len(shown) < len(rows):
        end = next(i for i, f in enumerate(folders) if f.name == rows[len(shown)].geometry_id)
    return ListOutput(total=len(folders), next_offset=end if end < len(folders) else None, geometries=shown, notes=damaged[:10])


# ---------------------------------------------------------------------------------------------- info
class InfoOutput(GeometrySummary):
    created: str = Field(description="When it was imported, ISO 8601, UTC.")
    source_path: str = Field(description="Where the STEP file was. A copy is kept with the geometry.")
    source_sha256: str
    bodies: list[BodyRow] = Field(description=f"The first {INFO_BODIES} bodies; geometry.bodies lists all.")
    cylinders: list[HoleGroup] = Field(description="Cylindrical faces grouped by radius and axis, round holes first: bolt holes and bores.")
    named_faces: dict[str, str] = Field(description="Face name from the STEP file -> its face ids. Names can be used in rules.")
    notes: list[str]


@command("geometry.info", summary="Overview of a geometry: check verdict, units, size, bodies, hole sizes, face names, repairs.",
         input=GeometryArgs, output=InfoOutput, tags=("geometry",))
def info(ctx: Context, args: GeometryArgs) -> InfoOutput:
    """Enough to plan where supports and loads go. For the faces themselves use geometry.faces, for a picture geometry.render,
    and for every check geometry.gate."""
    stored = open_geometry(ctx.workspace, args.geometry_id)
    m = stored.shown
    groups, names = hole_groups(m), named_faces(m)
    bodies = fit(body_rows(m.bodies[:INFO_BODIES]), INFO_CHARS)
    shown_groups = fit(groups[:INFO_GROUPS], INFO_CHARS)
    shown_names, room = {}, INFO_CHARS
    for name, ids in list(names.items())[:INFO_NAMES]:
        room -= len(name) + len(ids) + 6
        if room < 0:
            break
        shown_names[name] = ids
    notes = _import_notes(stored)
    for shown, everything, what, where in ((bodies, m.bodies, "bodies", "geometry.bodies lists all"),
                                           (shown_groups, groups, "groups of cylinders", "geometry.faces with surface_type 'cylinder' lists the faces"),
                                           (shown_names, names, "face names", "geometry.faces gives the name of every face")):
        if len(shown) < len(everything):
            notes.append(f"{len(shown)} of {len(everything)} {what} are listed; {where}")
    return InfoOutput(**_summary(stored), created=stored.created, source_path=m.source_path, source_sha256=m.source_sha256, bodies=bodies,
                      cylinders=shown_groups, named_faces=shown_names, notes=notes)


# ---------------------------------------------------------------------------------------------- gate
class GateArgs(GeometryArgs):
    only_problems: bool = Field(False, description="Leave out the checks that passed.")


class GateOutput(BaseModel):
    may_simulate: bool = Field(description="False: at least one blocking check failed, so this model must not be meshed or simulated.")
    verdict: str
    geometry_id: str
    name: str
    counts: dict[str, int] = Field(description="Number of checks by status: fail, warn, pass, info.")
    checks: list[CheckRow] = Field(description="Problems first: fail, then warn, then the others.")
    healing: Healing
    changed_limits: dict[str, str] = Field(description="Limits set differently from the default for this import.")
    notes: list[str]


@command("geometry.gate", summary="Full report of the geometry check: every check with its value, limit and faces, and the repairs.",
         input=GateArgs, output=GateOutput, tags=("geometry",))
def gate(ctx: Context, args: GateArgs) -> GateOutput:
    """The check ran at the import; this reads its report. Only 'fail' blocks simulation, and only a repaired part (in CAD,
    or by an approved repair) clears it. geometry.highlight with 'check' shows the faces a check names. The limits are
    defaults suggested by the engine; the owner can have them changed at the import."""
    stored = open_geometry(ctx.workspace, args.geometry_id)
    m = stored.model
    rows = [check_row(c) for c in m.gate.checks]
    counts = {s: sum(r.status == s for r in rows) for s in ("fail", "warn", "pass", "info")}
    wanted = [r for s in ("fail", "warn", "pass", "info") for r in rows if r.status == s and not (args.only_problems and s in ("pass", "info"))]
    shown = fit(wanted, LIST_CHARS * 3 // 4) if wanted else []
    notes = [f"{len(shown)} of {len(wanted)} checks are listed, problems first; the rest are in the geometry's {RECORD_NAME}"] if len(shown) < len(wanted) else []
    if any(r.faces for r in shown if r.status in ("fail", "warn")):
        notes.append("geometry.highlight with 'check' set to a code draws the faces that check names")
    return GateOutput(**verdict_fields(stored), counts=counts, checks=shown, healing=healing_summary(stored, room=HEALING_CHARS),
                      changed_limits=changed_limits(stored), notes=notes)


# -------------------------------------------------------------------------------------------- bodies
class BodiesArgs(GeometryArgs):
    limit: int = Field(40, ge=1, le=LIST_MAX, description="Most bodies to return.")
    offset: int = Field(0, ge=0, description="Skip this many; the answer's next_offset continues a list that was cut.")


class BodiesOutput(BaseModel):
    geometry_id: str
    name: str
    total: int = Field(description="Solid bodies in the geometry.")
    next_offset: int | None = Field(description="Give this as 'offset' to get the rest; null when the list is complete.")
    total_volume: float | None = Field(description="Volume of all bodies, m^3.")
    bodies: list[BodyRow]
    notes: list[str]


@command("geometry.bodies", summary="The solid bodies of a geometry: names, volumes, centres, boxes and which faces belong to each.",
         input=BodiesArgs, output=BodiesOutput, tags=("geometry",))
def bodies(ctx: Context, args: BodiesArgs) -> BodiesOutput:
    """Use it to assign materials: a study gives each body a material by body id or name. A mass is the volume times the density."""
    stored = open_geometry(ctx.workspace, args.geometry_id)
    m = stored.shown
    page = m.bodies[args.offset: args.offset + args.limit]
    shown = fit(body_rows(page), LIST_CHARS) if page else []
    end = args.offset + len(shown)
    return BodiesOutput(geometry_id=m.id, name=m.name, total=len(m.bodies), next_offset=end if page and end < len(m.bodies) else None,
                        total_volume=sized(sum(b.volume for b in m.bodies)), bodies=shown,
                        notes=[*part_notes(stored), *([] if m.gate.passed else ["volumes and centres of a broken body can be wrong"])])


# --------------------------------------------------------------------------------------------- faces
class FacesArgs(GeometryArgs):
    select: FaceSelector | None = Field(None, description=SELECT_DOC + " A 'nearest' rule nearly always needs geometry.highlight, which measures on the CAD shape. Default: every face.")
    surface_type: SurfaceType | None = Field(None, description="Of those, only faces of this kind.")
    body: int | None = Field(None, ge=1, description="Of those, only faces of this body id.")
    expect: int | None = Field(None, ge=1, description=EXPECT_DOC)
    order: Literal["id", "area"] = Field("id", description="id, or area with the largest face first.")
    limit: int = Field(50, ge=1, le=LIST_MAX, description="Most faces to return. An answer stops at about 60 faces to stay readable; next_offset continues it.")
    offset: int = Field(0, ge=0, description="Skip this many; the answer's next_offset continues a list that was cut.")


class FacesOutput(BaseModel):
    geometry_id: str
    name: str
    total: int = Field(description="Faces that match, also those not listed below.")
    face_ids: str = Field(description="Ids of all of them as ranges, e.g. '1-4, 9'. " + FACE_ID_DOC)
    total_area: float | None = Field(description="Area of all of them, m^2.")
    surface_types: list[SurfaceCount] = Field(description="All of them by kind of surface.")
    next_offset: int | None = Field(description="Give this as 'offset' to get the rest; null when the list is complete.")
    faces: list[FaceRow]
    notes: list[str]


@command("geometry.faces", summary="The faces of a geometry, or those a rule picks: id, name, kind, area, position and direction.",
         input=FacesArgs, output=FacesOutput, tags=("geometry",))
def faces(ctx: Context, args: FacesArgs) -> FacesOutput:
    """Use it to find the faces for a load, a support or a mesh refinement, and to test a rule before a study uses it. A rule
    that picks nothing is an error that names the closest faces. A rule survives a design change better than ids do. Confirm
    the choice with the owner through geometry.highlight."""
    stored = open_geometry(ctx.workspace, args.geometry_id)
    m = stored.model
    ids = pick_faces(m, args.select) if args.select is not None else [f.id for f in m.faces]
    m = stored.shown
    chosen = [m.face(i) for i in ids]
    chosen = [f for f in chosen if args.surface_type in (None, f.surface_type) and args.body in (None, f.body)]
    if args.body is not None and args.body > len(m.bodies):
        raise NotFoundError(f"geometry '{m.id}' has no body {args.body}", code="unknown_body", hint=f"body ids: 1 to {len(m.bodies)}" if m.bodies else "it has no solid body")
    if args.expect is not None and len(chosen) != args.expect:
        raise InputError(f"{counted(len(chosen), 'face')} match ({ranges((f.id for f in chosen), 300) or 'none'}), not {args.expect}",
                         code="unexpected_face_count", hint="narrow or widen the rule, or correct 'expect'")
    if args.order == "area":
        chosen.sort(key=lambda f: (-f.area, f.id))
    page = chosen[args.offset: args.offset + args.limit]
    shown = fit(face_rows(m, [f.id for f in page]), LIST_CHARS) if page else []
    end = args.offset + len(shown)
    rest = end if page and end < len(chosen) else None
    notes = part_notes(stored)
    if rest is not None:
        notes.append(f"{len(shown)} of {len(chosen)} faces are listed; continue with offset={rest}, or narrow the choice with select, surface_type or body")
    elif not page and chosen:
        notes.append(f"offset {args.offset} is past the last of {len(chosen)} faces")
    if any(f.body == 0 for f in chosen):
        notes.append("faces with body 0 belong to no solid body, so nothing can be computed on them")
    return FacesOutput(geometry_id=m.id, name=m.name, total=len(chosen), face_ids=ranges(f.id for f in chosen), total_area=sized(sum(f.area for f in chosen)),
                       surface_types=surface_counts(chosen), next_offset=rest, faces=shown, notes=notes)


# ---------------------------------------------------------------------------------------------- face
class FaceArgs(GeometryArgs):
    face_id: int = Field(ge=1, description=FACE_ID_DOC)


class FaceOutput(BaseModel):
    """One face with every digit that is stored."""

    geometry_id: str
    id: int = Field(description=FACE_ID_DOC)
    name: str | None = Field(description="Face name from the STEP file.")
    description: str = Field(description="The face in words, in the length unit of the STEP file.")
    body: int = Field(description="Id of the body it belongs to; 0 when it belongs to no solid body.")
    body_name: str | None
    surface_type: str
    area: float | None = Field(description="m^2")
    centroid: list[float | None] = Field(description="Area centroid (x, y, z), m. It lies off a curved face.")
    bbox_min: list[float | None] = Field(description="Smallest x, y, z of the face, m.")
    bbox_max: list[float | None] = Field(description="Largest x, y, z of the face, m.")
    normal: list[float | None] | None = Field(description="Unit normal pointing out of the material; planes only.")
    axis_origin: list[float | None] | None = Field(description="A point on the axis, m; the tip of a cone, the centre of a sphere or torus.")
    axis_direction: list[float | None] | None = Field(description="Unit direction of the axis; cylinders, cones and tori.")
    radius: float | None = Field(description="m. Cylinder or sphere radius; the larger radius of a torus.")
    is_hole: bool | None = Field(description="Cylinders: true when the face is the wall of a round hole.")
    n_edges: int
    rules: list[dict[str, Any]] = Field(description="Rules that pick exactly this face, for 'select' and for a study; the first survive a design change best.")
    checks: list[str] = Field(description="Codes of failed or warning geometry checks that name this face.")
    notes: list[str]


@command("geometry.face", summary="One face in detail: exact numbers, a description, and rules that pick exactly this face.",
         input=FaceArgs, output=FaceOutput, tags=("geometry",))
def face(ctx: Context, args: FaceArgs) -> FaceOutput:
    """Use 'rules' to turn a face id into a rule before it goes into a study: the rule still finds the face after the part has
    changed, the id may not."""
    from fea.geometry.select import describe_faces

    stored = open_geometry(ctx.workspace, args.geometry_id)
    m = stored.model
    if args.face_id > len(m.faces):
        raise NotFoundError(f"geometry '{m.id}' has no face {args.face_id}", code="unknown_face", hint=f"face ids: 1 to {len(m.faces)}" if m.faces else "it has no faces")
    f = stored.shown.face(args.face_id)
    return FaceOutput(
        geometry_id=m.id, id=f.id, name=f.name, description=describe_faces(m, [f.id])[0]["description"], body=f.body,
        body_name=m.body(f.body).name if 1 <= f.body <= len(m.bodies) else None, surface_type=f.surface_type, area=js(f.area), centroid=js(f.centroid),
        bbox_min=js(f.bbox[:3]), bbox_max=js(f.bbox[3:]), normal=js(f.normal), axis_origin=js(f.axis_origin), axis_direction=js(f.axis_direction),
        radius=js(f.radius), is_hole=f.is_hole, n_edges=f.n_edges, rules=suggested_rules(m, f),
        checks=list(dict.fromkeys(c.code for c in [*failed(m), *failed(m, "warn")] if f.id in c.where)),
        notes=part_notes(stored))


# -------------------------------------------------------------------------------------------- delete
class DeleteArgs(GeometryArgs):
    dependents: Literal["refuse", "delete", "keep"] = Field("refuse", description=(
        "What to do when meshes or studies were made from it. refuse: delete nothing, and say what depends on it. delete: delete those too. "
        "keep: leave them without their geometry, so that their face ids can no longer be looked up or shown. Ask the owner before 'delete' or 'keep'."))


class DeleteOutput(BaseModel):
    geometry_id: str
    deleted: bool
    freed_bytes: int = Field(description="Size of the removed files, pictures and deleted dependents included.")
    deleted_dependents: list[str] = Field(description="Meshes and studies that were deleted with it, e.g. 'mesh mesh_3f9a1c2b7d4e'.")
    orphaned: list[str] = Field(description="Meshes and studies that were made from it and stay without it.")
    notes: list[str]


@command("geometry.delete", summary="Permanently delete one stored geometry with its copy of the STEP file and its pictures.",
         input=DeleteArgs, output=DeleteOutput, read_only=False, destructive=True, tags=("geometry",))
def delete(ctx: Context, args: DeleteArgs) -> DeleteOutput:
    """There is no undo, but the STEP file it was imported from is not touched and can be imported again. When meshes or
    studies were made from it, nothing is deleted unless 'dependents' says what happens to those. Results are not affected:
    they keep their own copy of the mesh. Nothing is deleted while a queued or running job still needs it."""
    from fea.commands._studyio import refuse_while_in_use

    folder = find_folder(ctx.workspace, args.geometry_id)
    refuse_while_in_use(ctx.workspace, geometry_id=args.geometry_id)
    dependents, unread = _dependents(ctx.workspace, args.geometry_id)
    names = [f"{kind} {d.name}" for kind, d in dependents]
    unsure = [f"the record of {listed(unread, 10)} cannot be read, so it is not known whether it was made from this geometry"] if unread else []
    if names and args.dependents == "refuse":
        meshes = sum(kind == "mesh" for kind, _ in dependents)
        what = " and ".join(counted(n, *words) for n, words in ((meshes, ("mesh", "meshes")), (len(names) - meshes, ("study", "studies"))) if n)
        raise InputError(f"nothing was deleted: {what} depend{'s' if len(names) == 1 else ''} on geometry '{args.geometry_id}': {listed(names, 20)}",
                         code="geometry_in_use", details={"dependents": names},
                         hint="ask the owner, then give dependents='delete' to delete those too, or dependents='keep' to leave them without their geometry")
    if args.dependents == "delete":  # a job can name a mesh of this geometry and not the geometry
        for kind, d in dependents:
            if kind == "mesh":
                refuse_while_in_use(ctx.workspace, mesh_id=d.name)
    doomed = [folder, *(d for _, d in dependents if args.dependents == "delete")]
    freed = sum(p.stat().st_size for d in doomed for p in d.rglob("*") if p.is_file())
    remove_folders(doomed)
    gone, kept = (names, []) if args.dependents == "delete" else ([], names)
    log.info("deleted geometry %s (%d bytes), deleted with it: %s, orphaned: %s", args.geometry_id, freed, gone, kept)
    notes = unsure + [f"{len(names)} depended on it; the first {LIST_MAX} are listed"] * (len(names) > LIST_MAX)
    return DeleteOutput(geometry_id=args.geometry_id, deleted=True, freed_bytes=freed, deleted_dependents=gone[:LIST_MAX], orphaned=kept[:LIST_MAX], notes=notes)


def _dependents(ws: Workspace, geometry_id: str) -> tuple[list[tuple[str, Path]], list[str]]:
    """What was made from a geometry, as (kind, folder), and the items whose record cannot be read."""
    found, unread = [], []
    for kind, pattern in (("mesh", "meshes/*/mesh.json"), ("study", "studies/*/study.json")):
        for record in sorted(ws.root.glob(pattern)):
            if record.parent.name.startswith("."):  # being deleted
                continue
            try:
                data = json.loads(record.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                data = None
            if not isinstance(data, dict):
                unread.append(f"{kind} {record.parent.name}")
                continue
            meta = data.get("meta") if isinstance(data.get("meta"), dict) else {}
            if geometry_id in (data.get("geometry_id"), meta.get("geometry_id")):  # a mesh names it in 'meta', a study at the top
                found.append((kind, record.parent))
    return found, unread


# ------------------------------------------------------------------------------------------ pictures
class PictureArgs(GeometryArgs):
    width: int | None = Field(None, ge=MIN_PIXELS, le=MAX_PIXELS, description=f"Pixels. Default {PICTURE_SIZE[0]}, for a sheet {SHEET_SIZE[0]}.")
    height: int | None = Field(None, ge=MIN_PIXELS, le=MAX_PIXELS, description=f"Pixels. Default {PICTURE_SIZE[1]}, for a sheet {SHEET_SIZE[1]}.")


class FaceView(BaseModel):
    view: str
    seen_from: str = Field(description="Direction from the part to the camera, e.g. 'from +X -Y +Z (above)'.")
    visible: str = Field(description="Ids of the faces this view shows, as ranges.")


class FacePicture(BaseModel):
    """A picture of the part and what it shows."""

    geometry_id: str
    name: str
    may_simulate: bool = Field(description="False: the part failed the geometry check. The picture says so too.")
    description: str = Field(description="What the picture shows, in words, for a reader who cannot see it.")
    image: ImageOutput
    numbered: str = Field(description="Ids of the faces that carry their number in the picture, as ranges.")
    views: list[FaceView]
    not_visible: str = Field(description="Faces no view shows (hidden, or smaller than a pixel), as ranges; '' when every one is seen.")
    notes: list[str]


def _tessellated(model: GeometryModel) -> tuple[Any, set[int]]:
    """The CAD surface as triangles, and the ids of the faces that have any."""
    if not model.faces:
        raise GeometryError(f"geometry '{model.id}' has no faces to draw", code="not_drawable", hint="geometry.gate says what is wrong with it")
    from fea.mesh.surface import tessellate_model

    surface = tessellate_model(model)
    return surface, {int(i) for i in set(surface.tri_face.tolist())}


def _draw(work):
    """Run ``work()`` with one VTK window at a time; a missing or broken VTK or OpenGL becomes a platform error."""
    with _DRAW_LOCK:
        try:
            return work()
        except FeaError:
            raise
        except (ImportError, RuntimeError) as exc:
            log.exception("drawing a geometry failed")
            raise ToolMissingError(f"the picture could not be drawn: {exc}", code="render_failed",
                                   hint="rendering needs VTK and an OpenGL driver in a logged-in Windows session; run system.doctor") from exc


def _file(ctx: Context, model: GeometryModel, stem: str, args: BaseModel) -> Path:
    """A path in the geometry's renders folder that depends only on the arguments, so a repeated picture replaces its file."""
    folder = ctx.workspace.geometry_dir(model.id) / RENDERS_DIR
    folder.mkdir(exist_ok=True)
    return folder / f"{re.sub(r'[^A-Za-z0-9]+', '_', stem).strip('_')}_{content_id('v', args.model_dump(mode='json'))}.png"


def _heading(model: GeometryModel, text: str) -> str:
    """A picture heading; a part that failed the geometry check always says so, whatever the caller wrote."""
    return text if model.gate.passed else f"{text} [FAILED THE GEOMETRY CHECK]"


def _for_title(model: GeometryModel, heading: str, *, describe: bool) -> GeometryModel:
    """The record as the renderer gets it: its name goes into the heading, its faces into the list of names."""
    return model.model_copy(update={"name": heading, "faces": model.faces if describe else []})


def _views(drawn: Any) -> list[FaceView]:
    import numpy as np

    from fea.viz.faces import describe_direction

    return [FaceView(view=v.name, seen_from=describe_direction(np.asarray(v.direction)), visible=ranges(v.visible, 600)) for v in drawn.views]


def _with_number(drawn: Any, ids: Iterable[int]) -> str:
    """Which of these faces carry their number in at least one view, as ranges."""
    return ranges({lab.face for v in drawn.views for lab in v.labels} & {*ids})


def _undrawn(model: GeometryModel, wanted: Iterable[int], drawable: set[int]) -> list[str]:
    missing = [i for i in wanted if i not in drawable]
    return [f"{counted(len(missing), 'face')} could not be turned into triangles and cannot be drawn: {ranges(missing, 300)}"] if missing else []


# -------------------------------------------------------------------------------------------- render
class RenderArgs(PictureArgs):
    view: Literal["sheet"] | View = Field("sheet", description="'sheet' puts four views on one picture, so that nearly every face is seen. " + VIEW_DOC)
    bodies: list[int] | None = Field(None, min_length=1, description="Number only the faces of these body ids. Default: all bodies.")
    max_labels: int | None = Field(None, ge=1, le=MAX_LABELS_LIMIT, description=(
        f"Number up to this many faces, the largest first; of equal ones, some spread over the part. Default {MAX_LABELS}. Above 60 the numbers "
        "cover the part and the picture takes long."))


@command("geometry.render", summary="Picture of the part with its face ids written on the faces, as a sheet of four views or one view.",
         input=RenderArgs, output=FacePicture, long_running=True, read_only=False, destructive=False, idempotent=True, tags=("geometry", "render"))
def render(ctx: Context, args: RenderArgs) -> FacePicture:
    """A job, some 5 to 15 s. The number on a face is its CAD face id, the one that loads, supports and geometry.faces use; the
    colours only tell neighbours apart. A single view also lists names and sizes beside the part when it has few faces. To
    check a choice of faces use geometry.highlight."""
    stored = open_geometry(ctx.workspace, args.geometry_id)
    m = stored.model
    unknown = sorted(set(args.bodies or ()) - {b.id for b in m.bodies})
    if unknown:
        raise NotFoundError(f"geometry '{m.id}' has no body {listed(unknown)}", code="unknown_body", hint=f"body ids: {ranges(b.id for b in m.bodies) or 'none'}")
    wanted = [f.id for f in m.faces if args.bodies is None or f.body in args.bodies]
    ctx.progress(0.0, "loading the CAD shape")
    surface, drawable = _tessellated(m)
    can = [i for i in wanted if i in drawable]
    if not can:
        raise GeometryError(f"none of the {counted(len(wanted), 'face')} asked for can be drawn", code="not_drawable", hint="geometry.gate says what is wrong with the part")
    ctx.check_cancelled()
    ctx.progress(0.5, f"drawing {counted(len(m.faces), 'face')}")
    from fea.viz import faces as viz

    sheet = args.view == "sheet"
    size = (args.width or (SHEET_SIZE if sheet else PICTURE_SIZE)[0], args.height or (SHEET_SIZE if sheet else PICTURE_SIZE)[1])
    heading, labels = _heading(m, clip(m.name, 40)), args.max_labels or MAX_LABELS
    titled = _for_title(m, heading, describe=len(can) <= PANEL_FACES)
    path = _file(ctx, m, f"faces_{args.view}", args)
    if sheet:
        drawn = _draw(lambda: viz.render_face_sheet(surface, path, size=size, geometry=titled, face_ids=can, max_labels=labels))
    else:
        drawn = _draw(lambda: viz.render_faces(surface, path, view=args.view, size=size, geometry=titled, face_ids=can, max_labels=labels,
                                               caption=f"{heading}: CAD faces with their ids"))
    views = _views(drawn)
    seen = {i for v in drawn.views for i in v.visible}
    hidden = [i for i in can if i not in seen]
    crowded = sorted({i for v in drawn.views for i in v.unlabelled} - {lab.face for v in drawn.views for lab in v.labels})
    notes = [*part_notes(stored), *_undrawn(m, wanted, drawable)]
    if drawn.not_numbered:
        notes += [*drawn.notes, "geometry.faces lists every face; geometry.highlight shows any of them"]
    if crowded:
        notes.append(f"no room for the number of {counted(len(crowded), 'face')}: {ranges(crowded, 300)}")
    description = (f"{m.name}, {size_text(m)}, {counted(len(m.bodies), 'solid body', 'solid bodies')}, {counted(len(m.faces), 'face')}, seen "
                   f"{'; '.join(f'{v.view} {v.seen_from}' for v in views)}. The numbers are CAD face ids.")
    return FacePicture(geometry_id=m.id, name=m.name, may_simulate=m.gate.passed, description=description, numbered=_with_number(drawn, can), views=views,
                       image=ImageOutput(path=str(path), width=size[0], height=size[1], caption=f"{m.name}: CAD faces with their ids" + ("" if m.gate.passed else ". It failed the geometry check.")),
                       not_visible=ranges(hidden), notes=notes)


# ----------------------------------------------------------------------------------------- highlight
class HighlightArgs(PictureArgs):
    select: FaceSelector | None = Field(None, description=SELECT_DOC + " Give this or 'check'.")
    check: str | None = Field(None, description="In place of 'select': the code of a geometry check, e.g. 'free_edge', to show the faces it names.")
    expect: int | None = Field(None, ge=1, description=EXPECT_DOC)
    view: Literal["auto"] | View = Field("auto", description="'auto' takes the view, or the two views, that show the most of the chosen faces. " + VIEW_DOC)
    caption: str | None = Field(None, min_length=1, max_length=90, description="Heading of the picture, e.g. 'Fixed support: these two holes?'. Default: the face ids.")

    @model_validator(mode="after")
    def _one_choice(self):
        if (self.select is None) == (self.check is None):
            raise ValueError("give either 'select' or 'check'")
        return self


class HighlightOutput(FacePicture):
    n_faces: int = Field(description="Faces chosen.")
    face_ids: str = Field(description="Their ids as ranges, e.g. '1-4, 9'. " + FACE_ID_DOC)
    total_area: float | None = Field(description="Their area together, m^2. A pressure times this area is the force it makes.")
    faces: list[FaceRow] = Field(description=f"The first {HIGHLIGHT_ROWS} of them in numbers.")
    question: str = Field(description="What to ask the owner before a load or a support is put on these faces.")


@command("geometry.highlight", summary="Show the faces a rule picks in red on the grey part, to confirm them before loads or supports.",
         input=HighlightArgs, output=HighlightOutput, long_running=True, read_only=False, destructive=False, idempotent=True, tags=("geometry", "render"))
def highlight(ctx: Context, args: HighlightArgs) -> HighlightOutput:
    """A job, some 5 to 10 s. Show the picture to the owner and ask 'question' before a study uses the faces: a load on the wrong
    face gives a wrong answer that looks right. It takes every rule, also 'nearest', and returns the faces it picked."""
    stored = open_geometry(ctx.workspace, args.geometry_id)
    m = stored.model
    ctx.progress(0.0, "finding the faces")
    ids = _faces_of_check(m, args.check) if args.check is not None else pick_faces(m, args.select, args.expect, load_cad=True)  # type: ignore[arg-type]
    if args.check is not None and args.expect not in (None, len(ids)):
        raise InputError(f"check '{args.check}' names {counted(len(ids), 'face')}, not {args.expect}", code="unexpected_face_count", hint="leave out 'expect' with 'check'")
    ctx.check_cancelled()
    ctx.progress(0.2, "loading the CAD shape")
    surface, drawable = _tessellated(m)
    can = [i for i in ids if i in drawable]
    if not can:
        raise GeometryError(f"face {ranges(ids, 300)} cannot be drawn: it could not be turned into triangles", code="not_drawable",
                            hint="geometry.face gives its numbers; geometry.gate says what is wrong with the part")
    ctx.check_cancelled()
    ctx.progress(0.5, f"drawing {counted(len(can), 'chosen face')}")
    from fea.viz import faces as viz

    what = f"{counted(len(ids), 'face')} picked by {rule_text(args.select, m)}" if args.select is not None else f"{counted(len(ids), 'face')} named by the check '{args.check}'"
    size = (args.width or PICTURE_SIZE[0], args.height or PICTURE_SIZE[1])
    path = _file(ctx, m, "highlight", args)
    titled = _for_title(m, m.name, describe=len(can) <= NOTE_FACES)
    heading = _heading(m, args.caption or f"{clip(m.name, 40)}: {counted(len(can), 'chosen face')}, {ranges(can, 30)}")
    drawn = _draw(lambda: viz.highlight_faces(surface, can, path, caption=heading, view=args.view, size=size, geometry=titled, max_labels=MAX_LABELS))
    views = _views(drawn)
    seen = {i for v in drawn.views for i in v.visible}
    hidden = [i for i in can if i not in seen]
    shown = stored.shown
    rows = fit(face_rows(shown, ids[:HIGHLIGHT_ROWS]), JOB_LIST_CHARS)
    area = sized(sum(shown.face(i).area for i in ids))
    notes = [*part_notes(stored), *_undrawn(m, ids, drawable), *(drawn.notes if drawn.not_numbered else [])]
    if len(rows) < len(ids):
        notes.append(f"{len(rows)} of {len(ids)} faces are listed; geometry.faces gives the others")
    if hidden:
        notes.append(f"not seen in this picture: face {ranges(hidden, 300)}; give 'view' to look from another side")
    description = (f"{m.name} in pale grey with {what} in red: face {ranges(ids, 200)}. Seen {'; '.join(f'{v.view} {v.seen_from}' for v in views)}. "
                   + (f"The face: {rows[0].description}." if len(ids) == 1 else ""))
    return HighlightOutput(
        geometry_id=m.id, name=m.name, may_simulate=m.gate.passed, description=description.strip(), numbered=_with_number(drawn, can), views=views,
        image=ImageOutput(path=str(path), width=size[0], height=size[1], caption=args.caption or f"{m.name}: {what}"), not_visible=ranges(hidden), notes=notes,
        n_faces=len(ids), face_ids=ranges(ids), total_area=area, faces=rows,
        question=f"The picture shows {what} ({ranges(ids, 120)}). {'Is this the face you mean?' if len(ids) == 1 else 'Are these the faces you mean, and all of them?'}")


def _faces_of_check(m: GeometryModel, code: str) -> list[int]:
    known = {i.id for i in m.faces}
    where = sorted({i for c in m.gate.checks if c.code == code for i in c.where} & known)
    if where:
        return where
    naming = list(dict.fromkeys(c.code for c in m.gate.checks if c.where))
    hint = f"checks that name faces: {listed(naming)}" if naming else "no check of this geometry names a face"
    if code not in {c.code for c in m.gate.checks}:
        raise NotFoundError(f"geometry '{m.id}' has no check '{code}'", code="unknown_check", hint=hint)
    raise InputError(f"the check '{code}' names no faces", code="check_names_no_faces", hint=hint)


#: Every view this module offers must be one the renderer knows (checked by a test).
VIEW_NAMES: tuple[str, ...] = get_args(View)
