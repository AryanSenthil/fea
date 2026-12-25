"""Import a STEP file into the workspace: raw read, gate, optional healing, cached B-rep and record.

One import writes ``geometry/<id>/`` with a copy of the source (``source.step``), the shape exactly
as the engine uses it (``model.brep``, in the file's own length unit), the record every other engine
reads (``geometry.json``) and what the import did (``import.json``). The id is a hash of the source
bytes and the import options, so importing the same file with the same options again reuses the
folder. A failed gate still writes everything and returns the model with ``gate.passed == False``;
``require_gate`` is what stops the next step.

Face and body ids are the 1-based positions in ``TopExp.MapShapes_s`` order of the shape in
``model.brep``; the record is filled from that file as read back, so the two cannot drift apart.
"""

from __future__ import annotations

import json
import logging
import math
import os
import shutil
import time
from collections.abc import Mapping
from pathlib import Path
from typing import Any, Literal

import OCP
from OCP.Bnd import Bnd_Box
from OCP.BRep import BRep_Builder
from OCP.BRepBndLib import BRepBndLib
from OCP.BRepGProp import BRepGProp
from OCP.BRepTools import BRepTools
from OCP.GProp import GProp_GProps
from OCP.TopAbs import TopAbs_FACE, TopAbs_SOLID, TopAbs_VERTEX
from OCP.TopoDS import TopoDS, TopoDS_Shape

from fea.core.errors import GateFailure, GeometryError, InputError, NotFoundError
from fea.core.geometry import (
    SETTLED_MEASURES_CODE,
    BodyInfo,
    FaceInfo,
    GateCheck,
    GateReport,
    GeometryModel,
    HealingRecord,
)
from fea.core.workspace import Workspace, content_id, file_sha256
from fea.geometry.gate import (
    MAX_DETAIL_ITEMS,
    GateOptions,
    area_of,
    failed_checks,
    has_freeform,
    items,
    length_text,
    report_passes,
    run_gate,
    volume_of,
)
from fea.geometry.heal import (
    VOLUME_CHANGE_NEEDS_APPROVAL_REL,
    HealOptions,
    HealResult,
    changed_names,
    heal_shape_detailed,
    reader_repair_records,
    remap_names,
)
from fea.geometry.importer import ReaderMessage, StepData, read_step, shape_map
from fea.geometry.select import NAMES_CHANGED_CODE, check_name_rules, name_rules

log = logging.getLogger(__name__)

HealMode = Literal["never", "report", "apply"]

GEOMETRY_ID_PREFIX = "geo"
#: Part of every geometry id: raise it when an import would store something different for the same input.
IMPORT_VERSION = 3
SOURCE_NAME = "source.step"
BREP_NAME = "model.brep"
RECORD_NAME = "geometry.json"
IMPORT_LOG_NAME = "import.json"
#: The record and the B-rep must agree face by face on signed area to this fraction after the round trip.
BREP_ROUND_TRIP_REL_TOL = 1e-9
#: Reader messages listed in one check before "and N more".
MAX_LISTED_MESSAGES = 5
#: A healed part's volume counts as changed when it moved by more than this fraction.
VOLUME_CHANGE_REL_TOL = 1e-6
#: The stored volume of a body and area of a face come from OpenCascade's plain rule, because the mesher recognises them by
#: the same rule. On freeform faces the settled figure can differ; above this fraction it is stated in ``settled_measures``.
SETTLED_MEASURE_REL_TOL = 1e-5
#: Marks a healing record that describes a change which was worked out but not applied (with ``applied=False``).
PROPOSED_PREFIX = "proposed:"


def geometry_id(
    source_sha256: str,
    *,
    expect_bodies: int | None = None,
    heal: HealMode = "never",
    gate_options: GateOptions | None = None,
    heal_options: HealOptions | None = None,
    face_rules: Mapping[str, Any] | None = None,
) -> str:
    """The id an import of these bytes with these options gets (the display name is not part of it)."""
    gate_options = gate_options or GateOptions()
    heal_part = None
    if heal != "never":
        # the unit scale comes from the file, never from the caller
        heal_part = (heal_options or HealOptions()).model_dump(mode="json", exclude={"unit_scale_to_m"})
    if heal == "apply":  # an import made before this rule may hold a repair that it stops now, so it is not reused
        heal_part["volume_change_needs_approval_rel"] = VOLUME_CHANGE_NEEDS_APPROVAL_REL
    options = {
        "version": IMPORT_VERSION,
        "expect_bodies": expect_bodies,
        "heal": heal,
        "gate": gate_options.model_dump(mode="json"),
        "heal_options": heal_part,
    }
    if face_rules:  # left out otherwise, so that an import without rules keeps its id
        options["face_rules"] = {name: rule.model_dump(mode="json") for name, rule in sorted(name_rules(face_rules).items())}
    return content_id(GEOMETRY_ID_PREFIX, source_sha256, options)


def import_step(
    path: str | Path,
    workspace: Workspace,
    *,
    name: str | None = None,
    expect_bodies: int | None = None,
    heal: HealMode = "never",
    gate_options: GateOptions | None = None,
    heal_options: HealOptions | None = None,
    face_rules: Mapping[str, Any] | None = None,
) -> GeometryModel:
    """Read, check and store a STEP file; returns the model whether or not the gate passed.

    ``heal="never"`` stores the shape as read. ``"report"`` works out what healing would change and
    attaches that without applying it. ``"apply"`` heals; a change beyond
    ``heal_options.allowed_deviation``, or one of the volume beyond ``VOLUME_CHANGE_NEEDS_APPROVAL_REL``, is
    applied only with ``approved_beyond_tolerance=True``, otherwise the raw shape is stored and the gate
    fails with ``healing_needs_approval``. Healing is not run
    on a part that already passes the gate unless ``heal_options.even_if_gate_passes`` asks for it.

    ``face_rules`` maps a face name to the geometric rule that must pick the same faces. A name and its rule that
    disagree, or either of them picking nothing, fails the gate with ``face_name_rule``: a name can move to another
    face when the design changes, and a load would follow it. A name that a repair took off its face, or spread over
    another one, is listed by ``face_names_changed``, and selecting by it is an error from then on.
    """
    path = Path(path)
    if heal not in ("never", "report", "apply"):
        raise InputError(f"heal must be 'never', 'report' or 'apply', not {heal!r}", hint="use one of the three modes")
    if expect_bodies is not None and expect_bodies < 1:
        raise InputError("expect_bodies must be at least 1", hint="leave it out when the body count is not known")
    if not path.is_file():
        raise NotFoundError(f"no STEP file at {path}", hint="check the path")
    gate_options = gate_options or GateOptions()
    heal_options = heal_options or HealOptions()
    rules = name_rules(face_rules)

    sha = file_sha256(path)
    gid = geometry_id(sha, expect_bodies=expect_bodies, heal=heal, gate_options=gate_options, heal_options=heal_options, face_rules=rules)
    folder = workspace.geometry_dir(gid)
    cached = _cached(workspace, gid, sha)
    if cached is not None:
        if name is not None and name != cached.name:
            cached = cached.model_copy(update={"name": name})
            _write_text(folder / RECORD_NAME, cached.model_dump_json(indent=2))
        log.info("geometry %s reused from the cache (%s)", gid, path.name)
        return cached

    seconds: dict[str, float] = {}
    started = time.perf_counter()
    data = read_step(path)
    seconds["read"] = time.perf_counter() - started
    scale = data.unit_scale_to_m
    heal_options = heal_options.model_copy(update={"unit_scale_to_m": scale})

    records = reader_repair_records(data.strict_shape, data.shape, data.repaired_faces, heal_options) if data.repaired_faces else []
    checks = _file_checks(data, records, heal_options, gate_options)

    t = time.perf_counter()
    raw_report = run_gate(data.shape, scale, expect_bodies=expect_bodies, options=gate_options)
    seconds["gate"] = time.perf_counter() - t

    shape, face_names, body_names = data.shape, data.face_names, data.body_names
    gate_checks = list(raw_report.checks)
    healing_log: dict[str, Any] = {"requested": heal, "applied": False, "ran": False}
    if heal != "never" and raw_report.passed and not heal_options.even_if_gate_passes:
        message = "the part passes the geometry check as read, so healing was not run (HealOptions.even_if_gate_passes runs it anyway)"
        checks.append(GateCheck(code="healing", severity="info", passed=True, message=message, value=0.0, details={"ran": False}))
    elif heal != "never":
        healing_log["ran"] = True
        t = time.perf_counter()
        result = heal_shape_detailed(data.shape, heal_options)
        seconds["heal"] = time.perf_counter() - t
        healing_log.update(_healing_log(result))
        apply_it = heal == "apply" and result.changed and (not result.needs_approval or heal_options.approved_beyond_tolerance)
        if apply_it:
            shape = result.shape
            face_names = remap_names(data.face_names, result.face_map)
            body_names = remap_names(data.body_names, result.body_map)
            t = time.perf_counter()
            gate_checks = list(run_gate(shape, scale, expect_bodies=expect_bodies, options=gate_options).checks)
            seconds["gate_after_healing"] = time.perf_counter() - t
            healed = result.records("healed")
            records += healed
            healing_log["applied"] = True
            checks.append(_applied_check(healed, result, heal_options))
            other_names = changed_names(data.face_names, result.face_map)
            healing_log["changed_names"] = other_names
            if other_names:
                checks.append(_names_check(other_names))
        elif result.changed:
            proposed = [_as_proposed(r) for r in result.records("input")]
            records += proposed
            would_pass: bool | None = None
            if heal == "report" or result.within_tolerance:
                t = time.perf_counter()
                after = run_gate(result.shape, scale, expect_bodies=expect_bodies, options=gate_options)
                seconds["gate_after_healing"] = time.perf_counter() - t
                would_pass = after.passed
                healing_log["gate_after_healing"] = {"passed": after.passed, "failed": [c.code for c in failed_checks(after)]}
            checks.append(_proposed_check(heal, proposed, would_pass, result, heal_options))
        else:
            checks.append(
                GateCheck(
                    code="healing", severity="info", passed=True, message="healing found nothing to change", value=0.0, details={"ran": True}
                )  # fmt: skip
            )

    folder.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(path, folder / SOURCE_NAME)
    brep_path = folder / BREP_NAME
    if not BRepTools.Write_s(shape, str(brep_path)):
        raise GeometryError(
            f"could not write the B-rep cache {brep_path}", code="brep_not_written", hint="check that the workspace is writable"
        )
    stored = _read_brep(brep_path)
    _check_round_trip(shape, stored, brep_path)

    t = time.perf_counter()
    bodies, faces, describe_check = _describe(stored, scale, face_names, body_names)
    seconds["describe"] = time.perf_counter() - t
    if describe_check is not None:
        checks.append(describe_check)
    settled = _settled_measures(stored, scale, bodies, faces)
    if settled is not None:
        checks.append(settled)

    all_checks = checks + gate_checks
    model = GeometryModel(
        id=gid,
        name=name or path.stem,
        source_path=str(path.resolve()),
        source_sha256=sha,
        length_unit=data.length_unit,
        unit_scale_to_m=scale,
        bodies=bodies,
        faces=faces,
        gate=GateReport(passed=report_passes(all_checks), checks=all_checks),
        healing=records,
        brep_path=str(brep_path),
        bbox=_bbox_m(stored, scale),
    )
    if rules:
        all_checks = checks + check_name_rules(model, rules, shape=stored) + gate_checks
        model = model.model_copy(update={"gate": GateReport(passed=report_passes(all_checks), checks=all_checks)})
    seconds["total"] = time.perf_counter() - started
    import_log = {
        "import_version": IMPORT_VERSION,
        "opencascade": getattr(OCP, "__version__", None),
        "source_name": path.name,
        "options": {
            "expect_bodies": expect_bodies,
            "heal": heal,
            "gate": gate_options.model_dump(mode="json"),
            "heal_options": heal_options.model_dump(mode="json"),
            **({"face_rules": {name: rule.model_dump(mode="json") for name, rule in rules.items()}} if rules else {}),
        },
        "reader": {
            "schema": data.schema,
            "length_unit": data.length_unit,
            "unit_scale_to_m": scale,
            "unit_declared": data.unit_declared,
            "uncertainty_file_units": data.uncertainty,
            "assumed_codepage": data.assumed_codepage,
            "fixes": data.repairs,
            "repaired_faces": data.repaired_faces,
            "messages": [{"stage": m.stage, "level": m.level, "text": m.text} for m in data.messages],
        },
        "healing": healing_log,
        "seconds": {k: round(v, 4) for k, v in seconds.items()},
    }
    _write_text(folder / IMPORT_LOG_NAME, json.dumps(import_log, indent=2, default=str))
    _write_text(folder / RECORD_NAME, model.model_dump_json(indent=2))  # last: its presence marks a complete import
    log.info(
        "geometry %s imported from %s: %d bodies, %d faces, gate %s, %.2f s",
        gid, path.name, len(bodies), len(faces), "passed" if model.gate.passed else "failed", seconds["total"],
    )  # fmt: skip
    return model


def load_geometry(workspace: Workspace, geometry_id: str) -> GeometryModel:
    """The stored record of an imported geometry."""
    folder = workspace.geometry_dir(geometry_id)
    record = folder / RECORD_NAME
    if not record.is_file():
        raise NotFoundError(f"no geometry with id {geometry_id} in this workspace", hint="import the STEP file first")
    model = GeometryModel.model_validate_json(record.read_text(encoding="utf-8"))
    # the workspace may have been moved since the import: the B-rep is the one beside the record
    return model.model_copy(update={"brep_path": str(folder / BREP_NAME)})


def load_shape(model: GeometryModel) -> TopoDS_Shape:
    """The shape of a geometry from its cached B-rep, in the file's own length unit (not metres)."""
    path = Path(model.brep_path)
    if not path.is_file():
        raise NotFoundError(f"the B-rep cache of geometry {model.id} is missing ({path})", hint="import the STEP file again")
    return _read_brep(path)


def require_gate(model: GeometryModel) -> GeometryModel:
    """Return the model if its gate passed; raise ``GateFailure`` naming every failed check otherwise."""
    if model.gate.passed:
        return model
    failed = failed_checks(model.gate)
    summary = "; ".join(f"{c.code}: {c.message}" for c in failed[:MAX_LISTED_MESSAGES])
    more = f" (and {len(failed) - MAX_LISTED_MESSAGES} more)" if len(failed) > MAX_LISTED_MESSAGES else ""
    raise GateFailure(
        f"geometry {model.name!r} did not pass the geometry check: {summary}{more}",
        hint="fix the part in CAD and export again, or import with heal='report' to see what healing would change",
        details={
            "geometry_id": model.id,
            "failed": [{"code": c.code, "message": c.message, "where": c.where, "value": c.value, "limit": c.limit} for c in failed],
        },
    )


# ----------------------------------------------------------------------------- pieces
def _cached(workspace: Workspace, gid: str, sha: str) -> GeometryModel | None:
    folder = workspace.geometry_dir(gid)
    if not ((folder / RECORD_NAME).is_file() and (folder / BREP_NAME).is_file()):
        return None
    try:
        model = load_geometry(workspace, gid)
    except Exception as exc:  # noqa: BLE001 - a damaged record is rebuilt, not trusted
        log.warning("the cached record of geometry %s could not be read (%s); importing again", gid, exc)
        return None
    return model if model.source_sha256 == sha else None


def _write_text(path: Path, text: str) -> None:
    """Write a file so that a reader never sees it half written."""
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


def _read_brep(path: Path) -> TopoDS_Shape:
    shape = TopoDS_Shape()
    if not BRepTools.Read_s(shape, str(path), BRep_Builder()) or shape.IsNull():
        raise GeometryError(
            f"could not read the B-rep cache {path}", code="brep_unreadable", hint="import the STEP file again to rebuild it"
        )
    return shape


def _signed_areas(shape: TopoDS_Shape) -> list[float]:
    out = []
    for face in items(shape_map(shape, TopAbs_FACE)):
        props = GProp_GProps()
        BRepGProp.SurfaceProperties_s(face, props)
        out.append(props.Mass())
    return out


def _check_round_trip(shape: TopoDS_Shape, stored: TopoDS_Shape, path: Path) -> None:
    """The stored B-rep must list the same faces and bodies in the same order as the shape it was written from."""
    same_counts = all(shape_map(shape, k).Extent() == shape_map(stored, k).Extent() for k in (TopAbs_FACE, TopAbs_SOLID))
    a, b = _signed_areas(shape), _signed_areas(stored)
    same_faces = len(a) == len(b) and all(
        abs(x - y) <= BREP_ROUND_TRIP_REL_TOL * max(abs(x), abs(y), 1e-300) for x, y in zip(a, b, strict=False)
    )
    if not (same_counts and same_faces):
        raise GeometryError(
            f"the B-rep cache {path} does not list the same faces in the same order as the shape it was written from",
            code="brep_round_trip_mismatch",
            hint="this is a fault in the import, not in the part: report it with the STEP file",
        )


def _describe(
    shape: TopoDS_Shape, scale: float, face_names: dict[int, str], body_names: dict[int, str]
) -> tuple[list[BodyInfo], list[FaceInfo], GateCheck | None]:
    """Bodies and faces of the stored shape; a shape that cannot be described fails the gate."""
    from fea.geometry.inspect import describe_shape

    try:
        bodies, faces = describe_shape(shape, scale, face_names=face_names, body_names=body_names)
        return bodies, faces, None
    except Exception as exc:  # noqa: BLE001 - whatever stops the description, the import must still return a report
        log.warning("the shape could not be described: %s", exc)
        check = GateCheck(
            code="not_described",
            severity="fail",
            passed=False,
            message=f"the faces and bodies of the shape could not be listed: {exc}",
        )
        return [], [], check


def _names_check(changed: dict[str, dict[str, Any]]) -> GateCheck:
    """Names that stand for other faces than in the file; ``fea.geometry.select`` refuses to select by them."""
    said = [f"'{name}': {entry['what']}" for name, entry in list(changed.items())[:MAX_LISTED_MESSAGES]]
    more = f" (and {len(changed) - MAX_LISTED_MESSAGES} more)" if len(changed) > MAX_LISTED_MESSAGES else ""
    return GateCheck(
        code=NAMES_CHANGED_CODE, severity="warn", passed=False, value=float(len(changed)),
        message=f"the repair changed what {len(changed)} face name(s) stand for: {'; '.join(said)}{more}. Faces cannot be selected by these names",
        where=sorted({i for entry in changed.values() for i in entry["faces_after"]}), details={"names": changed},
    )  # fmt: skip


def _settled_measures(shape: TopoDS_Shape, scale: float, bodies: list[BodyInfo], faces: list[FaceInfo]) -> GateCheck | None:
    """Volumes and areas of a part with freeform faces, integrated until they settle, where the stored figure is off."""
    if not faces or not has_freeform(shape):
        return None

    def off(stored: float, settled: float) -> float:
        return abs(stored - settled) / max(abs(settled), 1e-300)

    volumes = {b.id: abs(volume_of(s)) * scale**3 for b, s in zip(bodies, items(shape_map(shape, TopAbs_SOLID)), strict=True)}
    areas = {f.id: math.copysign(area_of(s), f.area) * scale**2 for f, s in zip(faces, items(shape_map(shape, TopAbs_FACE)), strict=True)}
    worst_volume = max((off(b.volume, volumes[b.id]) for b in bodies), default=0.0)
    other = {f.id: areas[f.id] for f in faces if off(f.area, areas[f.id]) > SETTLED_MEASURE_REL_TOL}
    if worst_volume <= SETTLED_MEASURE_REL_TOL and not other:
        return None
    message = (
        "the part has freeform faces, whose size is only found by refining: the volume settles at "
        f"{sum(volumes.values()):.6g} m^3, up to {worst_volume:.2g} of it away from the first estimate; {len(other)} face area(s) differ as well"
    )
    return GateCheck(
        code=SETTLED_MEASURES_CODE, severity="info", passed=True, message=message, value=worst_volume,
        details={"volumes_m3": {str(i): v for i, v in volumes.items()}, "areas_m2": {str(i): a for i, a in other.items()}},
    )  # fmt: skip


def _bbox_m(shape: TopoDS_Shape, scale: float) -> tuple[float, float, float, float, float, float]:
    """The bounding box in metres; from the vertices when the faces give no finite box."""
    box = Bnd_Box()
    try:
        BRepBndLib.AddOptimal_s(shape, box, False, False)
        if not box.IsVoid():
            lo, hi = box.CornerMin(), box.CornerMax()
            values = (lo.X(), lo.Y(), lo.Z(), hi.X(), hi.Y(), hi.Z())
            if all(math.isfinite(v) and abs(v) < 1e99 for v in values):
                return tuple(v * scale for v in values)  # type: ignore[return-value]
    except Exception as exc:  # noqa: BLE001 - fall back to the vertices
        log.debug("no bounding box from the faces: %s", exc)
    from OCP.BRep import BRep_Tool

    points = [BRep_Tool.Pnt_s(TopoDS.Vertex(v)) for v in items(shape_map(shape, TopAbs_VERTEX))]
    if not points:
        return (0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
    xs, ys, zs = [p.X() for p in points], [p.Y() for p in points], [p.Z() for p in points]
    return tuple(v * scale for v in (min(xs), min(ys), min(zs), max(xs), max(ys), max(zs)))  # type: ignore[return-value]


def _listed(messages: list[ReaderMessage]) -> str:
    texts = [m.text for m in messages[:MAX_LISTED_MESSAGES]]
    more = f" (and {len(messages) - MAX_LISTED_MESSAGES} more)" if len(messages) > MAX_LISTED_MESSAGES else ""
    return "; ".join(texts) + more


def _uncertainty_check(data: StepData, gate_options: GateOptions) -> GateCheck:
    """The accuracy the file claims for itself, against the same limit as the shape's own tolerances.

    OpenCascade 8 does not copy this figure onto the shape, so the gate's tolerance checks cannot see it.
    """
    if data.uncertainty is None:
        return GateCheck(code="file_uncertainty_large", severity="warn", passed=True, message="the file states no length uncertainty")
    scale = data.unit_scale_to_m
    box = _bbox_m(data.shape, scale)
    diagonal = math.dist(box[:3], box[3:])
    limit = max(gate_options.tolerance_warn_abs_m, gate_options.tolerance_warn_rel * diagonal)
    value = data.uncertainty * scale
    if value <= limit:
        message = f"the file states a length uncertainty of {length_text(value)}"
        return GateCheck(code="file_uncertainty_large", severity="warn", passed=True, message=message, value=value, limit=limit)
    message = (
        f"the file states a length uncertainty of {length_text(value)}, above {length_text(limit)}: "
        "the CAD system that wrote it treats gaps of that size as closed"
    )
    return GateCheck(code="file_uncertainty_large", severity="warn", passed=False, message=message, value=value, limit=limit)


def _file_checks(
    data: StepData, reader_records: list[HealingRecord], heal_options: HealOptions, gate_options: GateOptions
) -> list[GateCheck]:
    """Checks on the file itself: what the reader said, the unit, its stated accuracy, and what the reader repaired."""
    fails = [m for m in data.messages if m.level == "fail"]
    warnings = [m for m in data.messages if m.level == "warning" and m.stage in ("load", "transfer")]
    checks = [
        GateCheck(
            code="step_transfer_failed",
            severity="fail",
            passed=not fails,
            message=f"the STEP reader could not translate part of the file: {_listed(fails)}" if fails else "the STEP reader translated every entity",
            value=float(len(fails)),
            details={"messages": [m.text for m in fails[:MAX_DETAIL_ITEMS]], "n_messages": len(fails)},
        ),
        GateCheck(
            code="reader_warnings",
            severity="info",
            passed=True,
            message=f"the STEP reader gave {len(warnings)} warning(s): {_listed(warnings)}" if warnings else "the STEP reader gave no warnings",
            value=float(len(warnings)),
            details={"messages": [m.text for m in warnings[:MAX_DETAIL_ITEMS]], "n_messages": len(warnings)},
        ),
        GateCheck(
            code="unit_not_declared",
            severity="warn",
            passed=data.unit_declared,
            message="the file declares its length unit" if data.unit_declared else "the file declares no length unit; millimetres were assumed",
            details={"unit": data.length_unit},
        ),
    ]
    if data.assumed_codepage:
        given = sorted({*data.face_names.values(), *data.body_names.values()})
        odd = [n for n in given if not n.isascii()]
        listed = ", ".join(repr(n) for n in odd[:MAX_LISTED_MESSAGES]) or "none of a face or body"
        checks.append(
            GateCheck(
                code="names_not_utf8", severity="warn", passed=False, value=float(len(odd)),
                message=f"the file's text is not UTF-8, as STEP asks for, and was read as {data.assumed_codepage}. Names with other letters: {listed}. "
                "Compare them with the CAD system before a face is selected by name",
                details={"codepage": data.assumed_codepage, "names": odd[:MAX_DETAIL_ITEMS]},
            )  # fmt: skip
        )
    checks.append(_uncertainty_check(data, gate_options))
    if not reader_records:
        checks.append(
            GateCheck(code="reader_repair", severity="info", passed=True, message="the file was read with every reader-side fix off", value=0.0)
        )
        return checks
    record = reader_records[0]
    ok = record.within_tolerance
    checks.append(
        GateCheck(
            code="reader_repair",
            severity="info" if ok else "fail",
            passed=ok,
            message=record.message,
            where=record.where,
            value=record.max_deviation,
            limit=heal_options.allowed_deviation,
            details={"fixes": data.repairs, "n_faces": len(record.where)},
        )
    )
    return checks


def _as_proposed(record: HealingRecord) -> HealingRecord:
    """Mark a healing record as a change that was worked out but not applied."""
    return record.model_copy(
        update={
            "operation": PROPOSED_PREFIX + record.operation,
            "message": "Proposed, not applied: " + record.message,
            "applied": False,
        }
    )


def _largest(records: list[HealingRecord]) -> float | None:
    values = [r.max_deviation for r in records]
    if any(v is None for v in values):
        return None
    return max((v for v in values if v is not None), default=0.0)


def _moved_text(records: list[HealingRecord]) -> str:
    largest = _largest(records)
    return "a change whose size could not be measured" if largest is None else f"a largest movement of {length_text(largest)}"


def _where(records: list[HealingRecord]) -> list[int]:
    return sorted({i for r in records for i in r.where})


def _volume_text(result: HealResult) -> str:
    """A sentence on the part's volume before and after, when healing changed it (turning a face over can)."""
    before, after = result.before["volume"], result.after["volume"]
    unit = result.options.unit_scale_to_m**3
    if before is None and after is not None:
        return f" Before the repair no body was closed, so its volume of {after * unit:.6g} m^3 can only be compared with the CAD system."
    if before is None or after is None or abs(after - before) <= VOLUME_CHANGE_REL_TOL * max(abs(before), abs(after)):
        return _body_volume_text(result)
    return f" The computed volume goes from {before * unit:.6g} to {after * unit:.6g} m^3.{_body_volume_text(result)}"


def _body_volume_text(result: HealResult) -> str:
    """Which bodies of several changed their own volume by more than the limit; the total can hide them."""
    changed = result.changed_bodies
    if not changed or len(result.before["body_volumes"]) < 2:
        return ""
    more = f" and {len(changed) - MAX_LISTED_MESSAGES} more" if len(changed) > MAX_LISTED_MESSAGES else ""
    return (f" The volume of body {', '.join(map(str, changed[:MAX_LISTED_MESSAGES]))}{more} changes by more than "
            f"{VOLUME_CHANGE_NEEDS_APPROVAL_REL:.0%}.")


def _beyond_text(records: list[HealingRecord], result: HealResult, options: HealOptions) -> str:
    """What of a repair is beyond what may be done without the owner: a movement, the volume, or both."""
    said = []
    if any(not r.within_tolerance for r in records):
        said.append(f"{_moved_text(records)}, more than the allowed {length_text(options.allowed_deviation)}")
    else:
        said.append(_moved_text(records))
    if not result.volume_within_limit:
        said.append(f"and the volume changes by more than {VOLUME_CHANGE_NEEDS_APPROVAL_REL:.0%}")
    return ", ".join(said)


def _healing_details(records: list[HealingRecord], result: HealResult) -> dict[str, Any]:
    unit = result.options.unit_scale_to_m**3
    before, after = result.before["volume"], result.after["volume"]
    return {
        "ran": True,
        "operations": sorted({r.operation.removeprefix(PROPOSED_PREFIX) for r in records}),
        "volume_before_m3": None if before is None else before * unit,
        "volume_after_m3": None if after is None else after * unit,
        "volume_within_limit": result.volume_within_limit,
        **({"rewritten_faces": result.rewritten_faces} if result.rewritten_faces else {}),
    }


def _rewritten_text(result: HealResult) -> str:
    n = len(result.rewritten_faces)
    return f" {n} more face(s) of the shape as read were made anew with no measurable difference." if n else ""


def _applied_check(records: list[HealingRecord], result: HealResult, options: HealOptions) -> GateCheck:
    details = _healing_details(records, result)
    beyond = [r for r in records if not r.within_tolerance]
    operations = ", ".join(sorted({r.operation for r in records}))
    if result.needs_approval:
        message = (
            f"healing was applied with the owner's approval: {len(records)} change(s) ({operations}), "
            f"{_beyond_text(records, result, options)}.{_volume_text(result)}{_rewritten_text(result)}"
        )
        return GateCheck(
            code="healing_beyond_tolerance", severity="warn", passed=False, message=message,
            where=_where(beyond or records), value=_largest(records), limit=options.allowed_deviation, details=details,
        )  # fmt: skip
    message = (
        f"healing was applied: {len(records)} change(s) ({operations}), {_moved_text(records)}, "
        f"within the allowed {length_text(options.allowed_deviation)}.{_volume_text(result)}{_rewritten_text(result)}"
    )
    return GateCheck(
        code="healing", severity="info", passed=True, message=message,
        where=_where(records), value=_largest(records), limit=options.allowed_deviation, details=details,
    )  # fmt: skip


def _proposed_check(
    heal: HealMode, proposed: list[HealingRecord], would_pass: bool | None, result: HealResult, options: HealOptions
) -> GateCheck:
    details = {**_healing_details(proposed, result), "would_pass": would_pass}
    operations = ", ".join(sorted({r.operation.removeprefix(PROPOSED_PREFIX) for r in proposed}))
    outcome = _volume_text(result) + _rewritten_text(result)
    outcome += "" if would_pass is None else (" With them the geometry check would pass." if would_pass else " With them the geometry check would still fail.")
    beyond = [r for r in proposed if not r.within_tolerance]
    if heal == "apply":  # asked for, but beyond what may be done without the owner
        message = (
            f"healing was not applied: it would make {len(proposed)} change(s) ({operations}), {_beyond_text(proposed, result, options)}; "
            f"that needs the owner's approval (HealOptions.approved_beyond_tolerance).{outcome}"
        )
        return GateCheck(
            code="healing_needs_approval", severity="fail", passed=False, message=message,
            where=_where(beyond or proposed), value=_largest(proposed), limit=options.allowed_deviation, details=details,
        )  # fmt: skip
    needs = " Making them needs the owner's approval." if result.needs_approval else ""
    message = f"healing was only worked out, not applied: it would make {len(proposed)} change(s) ({operations}), {_moved_text(proposed)}.{outcome}{needs}"
    return GateCheck(
        code="healing", severity="info", passed=True, message=message,
        where=_where(proposed), value=_largest(proposed), limit=options.allowed_deviation, details=details,
    )  # fmt: skip


def _healing_log(result: HealResult) -> dict[str, Any]:
    return {
        "changed": result.changed,
        "within_tolerance": result.within_tolerance,
        "volume_within_limit": result.volume_within_limit,
        "max_deviation_m": result.max_deviation_m,
        "before_shape_units": result.before,
        "after_shape_units": result.after,
        "face_map": {str(k): v for k, v in result.face_map.items() if v != [k]},
        "body_map": {str(k): v for k, v in result.body_map.items() if v != [k]},
        "rewritten_faces": result.rewritten_faces,
    }
