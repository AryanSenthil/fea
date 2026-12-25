"""Shared by the study, materials and set-up commands: the study store, selection rules, and what may block a run.

This module registers no command. A study is stored as it was written: a rule that picks faces or bodies stays a
rule and is settled against the geometry only when the study is checked, drawn or run. Every change is validated
against the contract (``fea.core.study.StudySpec``) and kept as a revision, so two states can be compared.

::

    studies/<study_id>/study.json              the current study and the list of its revisions
    studies/<study_id>/revisions/0003.json     one file per revision: the study as it was then, and what changed
    studies/<study_id>/runs/<result_id>.json   one small file per result made from the study

Module-level imports are light (pydantic and the contracts). The studies engines (NumPy, SciPy) are imported
inside functions, and OpenCascade is loaded only by a job that asks for it (``load_cad=True``).
"""

from __future__ import annotations

import json
import logging
import os
import shutil
import subprocess
import sys
import threading
import time
import uuid
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any

from pydantic import ValidationError

from fea.commands._geometryio import (
    StoredGeometry,
    check_id,
    clip,
    counted,
    failed,
    gate_notes,
    is_id,
    open_geometry,
    part_notes,
    pick_faces,
    ranges,
)
from fea.commands._meshio import (
    ARRAYS_NAME,
    FTETWILD,
    StoredMesh,
    length_text,
    open_mesh,
    size_note,
    write_json,
)
from fea.commands._meshio import record_folders as mesh_folders
from fea.commands._meshio import summary as mesh_summary
from fea.commands._resultio import listed, mesh_name
from fea.core.errors import (
    FeaError,
    GateFailure,
    InputError,
    MeshError,
    NotFoundError,
    SelectionError,
    ToolMissingError,
)
from fea.core.study import StudySpec, StudyType
from fea.core.workspace import Workspace, new_id

if TYPE_CHECKING:
    from fea.core.geometry import GeometryModel
    from fea.core.materials import Material

log = logging.getLogger(__name__)

# ------------------------------------------------------------ named constants (the owner may change them)
RECORD_NAME = "study.json"
REVISIONS_DIR, RUNS_DIR = "revisions", "runs"
STUDY_FORMAT, STUDY_FORMAT_VERSION = "fea-study", 1
ID_PREFIX = "study"
#: Workspaces this process has served that are remembered, newest first (see ``find_anywhere``).
WORKSPACES_REMEMBERED = 8
#: Preflight checks nobody can override: without one definite material for every body there is nothing to solve.
NOT_OVERRIDABLE = ("material_missing", "material_unknown", "material_overlap")
#: The arguments of study.run that carry the owner's yes.
ACCEPT_GEOMETRY, ACCEPT_MESH, ACCEPT_MESH_SIGNS = "owner_accepts_failed_geometry", "owner_accepts_mesh", "owner_accepts_mesh_warnings"
#: Characters of one point in an answer or an error.
POINT_CHARS = 700
#: Lists of a study whose items can hold a rule for faces or bodies, in the order they are shown.
ITEM_LISTS = ("materials", "supports", "loads", "thermal", "contacts", "initial_velocity")
FACE_FIELDS = ("faces", "faces_a", "faces_b")
#: Part name of the edges of a support, which hold two rules of their own (see ``items_with_rules``).
EDGES = "supports.edges"
#: Study types solved for one unknown per node (temperature); the others have three (displacement).
ONE_UNKNOWN_PER_NODE = (StudyType.THERMAL, StudyType.ELECTRONICS_COOLING)
#: Study types that the in-house path runs with the explicit dynamics engine.
EXPLICIT_TYPES = (StudyType.QUASI_STATIC, StudyType.DYNAMIC)

_WRITE_LOCK = threading.RLock()  # one writer at a time; the engine process is the only writer of a workspace
_SEEN: list[Path] = []
_SEEN_LOCK = threading.Lock()


def now_text() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


# ------------------------------------------------------------------------------------------- the store
@dataclass
class StoredStudy:
    """One study of the workspace: its record and the study itself, validated."""

    folder: Path
    record: dict[str, Any]
    spec: StudySpec

    @property
    def id(self) -> str:
        return self.folder.name

    @property
    def revision(self) -> int:
        return int(self.record.get("revision") or 1)

    @property
    def created(self) -> str:
        return str(self.record.get("created") or "")

    @property
    def updated(self) -> str:
        return str(self.record.get("updated") or "")

    @property
    def history(self) -> list[dict[str, Any]]:
        """One entry per revision, oldest first: revision, at, change, note, n_changes."""
        return list(self.record.get("history") or [])


def remember(ws: Workspace) -> None:
    """Note a workspace this process serves, so that ``find_anywhere`` can look a study up from its id alone."""
    with _SEEN_LOCK:
        if ws.root in _SEEN:
            _SEEN.remove(ws.root)
        _SEEN.insert(0, ws.root)
        del _SEEN[WORKSPACES_REMEMBERED:]


def record_folders(ws: Workspace) -> list[Path]:
    """Folders that hold a study, the one changed last first."""
    root = ws.root / "studies"
    if not root.is_dir():
        return []
    found = [(d.joinpath(RECORD_NAME).stat().st_mtime_ns, d.name, d) for d in root.iterdir() if is_id(d.name) and (d / RECORD_NAME).is_file()]
    return [d for _, _, d in sorted(found, reverse=True)]


def check_study_id(study_id: Any) -> None:
    """Refuse a study id that is not written as the store writes it (see ``check_id``)."""
    check_id(study_id, "study", "study_3f9a1c2b7d", "study.list")


def find_folder(ws: Workspace, study_id: str) -> Path:
    """The folder of a stored study; an unknown id gives an error that lists the ids that exist."""
    check_study_id(study_id)  # also keeps '..' and separators out of the path
    folder = ws.study_dir(study_id)
    if not (folder / RECORD_NAME).is_file():
        ids = [d.name for d in record_folders(ws)]
        hint = f"stored studies, the one changed last first: {listed(ids, 20)}" if ids else "this workspace holds no study yet; study.create makes one"
        raise NotFoundError(f"no study '{study_id}' in this workspace", code="unknown_study", hint=hint)
    return folder


def parse_study(data: Any, command: str) -> StudySpec:
    """A study from JSON data, with the project's own error for anything the contract refuses."""
    from fea.engine.registry import input_error

    try:
        return StudySpec.model_validate(data)
    except ValidationError as exc:
        raise input_error(exc, StudySpec, command=command) from None


def _read(path: Path, study_id: str) -> dict[str, Any]:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(data, dict) or not isinstance(data.get("study"), dict):
            raise ValueError("it is not a study record")
    except (OSError, ValueError) as exc:
        raise FeaError(f"the record of study '{study_id}' cannot be read ({path.name}): {exc}", code="damaged_study",
                       hint="study.delete removes the damaged study; a stored result still holds the study it was run with") from exc
    return data


def _from_record(data: dict[str, Any], study_id: str) -> StudySpec:
    try:
        return StudySpec.model_validate(data["study"])
    except ValidationError as exc:
        from fea.engine.registry import input_error

        said = input_error(exc, StudySpec)  # names every field that the contract refuses now
        study = data["study"]
        raise FeaError(f"the stored study '{study_id}' no longer fits the study contract: {clip(said.message, 600)}", code="damaged_study",
                       hint="it was written by another version; study.delete removes it",
                       details={"errors": said.details.get("errors", []), "revision": data.get("revision"),
                                **{key: study.get(key) for key in ("name", "type", "geometry_id")}}) from exc


def open_study(ws: Workspace, study_id: str) -> StoredStudy:
    """Read a stored study as it was written."""
    remember(ws)
    folder = find_folder(ws, study_id)
    record = _read(folder / RECORD_NAME, study_id)
    return StoredStudy(folder, record, _from_record(record, study_id))


def _revision_path(folder: Path, revision: int) -> Path:
    return folder / REVISIONS_DIR / f"{revision:04d}.json"


def spec_at(stored: StoredStudy, revision: int | None) -> StudySpec:
    """The study as it was at a revision; None or the current number gives the current one."""
    if revision is None or revision == stored.revision:
        return stored.spec
    path = _revision_path(stored.folder, revision)
    if not 1 <= revision <= stored.revision or not path.is_file():
        raise NotFoundError(f"study '{stored.id}' has no revision {revision}", code="unknown_revision",
                            hint=f"it has revisions 1 to {stored.revision}; study.get lists them")
    return _from_record(_read(path, stored.id), stored.id)


def _dump(spec: StudySpec) -> dict[str, Any]:
    return spec.model_dump(mode="json")


def _write(folder: Path, record: dict[str, Any], entry: dict[str, Any], changes: Sequence[str]) -> None:
    (folder / REVISIONS_DIR).mkdir(parents=True, exist_ok=True)
    write_json(_revision_path(folder, entry["revision"]), {**entry, "changes": list(changes), "study": record["study"], "mesh_written": record.get("mesh_written") or []})
    write_json(folder / RECORD_NAME, record)  # last: the record is what makes a revision count


def new_study(ws: Workspace, spec: StudySpec, *, change: str, note: str = "", mesh_written: Sequence[str] | None = None) -> StoredStudy:
    """Store a study under a new id as revision 1.

    ``mesh_written`` names the mesh settings the caller wrote. The study itself cannot tell a setting that was given at its
    default from one that was left out, and 'accurate', which is the default, matters most when the mesh is a quick one."""
    remember(ws)
    with _WRITE_LOCK:
        folder = ws.study_dir(new_id(ID_PREFIX))
        folder.mkdir(parents=True)
        at = now_text()
        entry = {"revision": 1, "at": at, "change": change, "note": note, "n_changes": 0}
        record = {"format": STUDY_FORMAT, "format_version": STUDY_FORMAT_VERSION, "study_id": folder.name, "geometry_id": spec.geometry_id,
                  "created": at, "updated": at, "revision": 1, "study": _dump(spec), "history": [entry]}
        if mesh_written:
            record["mesh_written"] = list(mesh_written)
        _write(folder, record, entry, [])
    return StoredStudy(folder, record, spec)


def mesh_written_at(stored: StoredStudy, revision: int | None) -> list[str] | None:
    """The mesh settings the caller had written into the study at a revision (see ``new_study``); None when the record does not say."""
    record = stored.record if revision is None or revision == stored.revision else _read(_revision_path(stored.folder, revision), stored.id)
    return record.get("mesh_written", stored.record.get("mesh_written")) or None  # a revision from before each kept its own: the study's


def _mesh_not_default(spec: StudySpec) -> list[str]:
    defaults = type(spec.mesh)()
    return [name for name in type(spec.mesh).model_fields if getattr(spec.mesh, name) != getattr(defaults, name)]


def changes_in_words(before: StudySpec, after: StudySpec) -> list[str]:
    """What changed between two studies, one sentence each; the options in ``solver.extra`` one by one, not as two whole lists."""
    from fea.studies.describe import diff_studies

    old, new = before.solver.extra, after.solver.extra
    same_extra = after.model_copy(update={"solver": after.solver.model_copy(update={"extra": old})})
    out = diff_studies(before, same_extra)
    for key in [*old, *(k for k in new if k not in old)]:
        if key not in new:
            out.append(f"Solver option '{key}' removed; it was {old[key]!r}.")
        elif key not in old:
            out.append(f"Solver option '{key}' added: {new[key]!r}.")
        elif new[key] != old[key]:
            out.append(f"Solver option '{key}' changed from {old[key]!r} to {new[key]!r}.")
    return out


def new_revision(ws: Workspace, study_id: str, make: Any, *, change: str, note: str = "", expect_revision: int | None = None,
                 mesh_written: Callable[[list[str]], list[str]] | None = None) -> tuple[StoredStudy, list[str]]:
    """Change a study and keep the new state as the next revision.

    ``make(spec)`` returns the changed study; it is called with the current one while no other change can come in
    between. ``mesh_written(names)`` returns the mesh settings the caller has written after this change (see ``new_study``), from
    those before it. Returns the stored study and what changed, in words. A change that changes nothing adds no revision.
    """
    with _WRITE_LOCK:
        stored = open_study(ws, study_id)
        if expect_revision is not None and expect_revision != stored.revision:
            raise InputError(f"study '{study_id}' is at revision {stored.revision}, not {expect_revision}: it was changed in the meantime",
                             code="revision_conflict", hint="read it again with study.get, then repeat the change with the new revision number")
        spec = make(stored.spec)
        had = [str(name) for name in stored.record.get("mesh_written") or _mesh_not_default(stored.spec)]
        written = mesh_written(had) if mesh_written is not None else had
        if spec == stored.spec and set(written) == set(had):
            return stored, []
        changes = changes_in_words(stored.spec, spec)
        if not changes and spec == stored.spec:  # only whether a setting that has its default was asked for
            changes = [f"Mesh setting {what}: mesh.{name}, which has its default value." for what, names, others in (("taken out", had, written), ("asked for", written, had))
                       for name in names if name not in others]
        changes = changes or ["A setting that the comparison does not put into words changed; study.get shows the study."]
        at = now_text()
        entry = {"revision": stored.revision + 1, "at": at, "change": change, "note": note, "n_changes": len(changes)}
        record = {**stored.record, "geometry_id": spec.geometry_id, "updated": at, "revision": entry["revision"], "study": _dump(spec),
                  "mesh_written": written, "history": [*stored.history, entry]}  # geometry_id at the top: geometry.delete looks there for what depends on a part
        _write(stored.folder, record, entry, changes)
    return StoredStudy(stored.folder, record, spec), changes


def revision_changes(stored: StoredStudy, revision: int) -> list[str]:
    """What a revision changed, as it was written down then; empty for the first one."""
    path = _revision_path(stored.folder, revision)
    if not path.is_file():
        return []
    return [str(c) for c in _read(path, stored.id).get("changes") or []]


def remove_study(stored: StoredStudy) -> None:
    """Move a study aside under a hidden name, then delete it, so that it leaves every listing at once."""
    with _WRITE_LOCK:
        trash = stored.folder.with_name(f".{stored.folder.name}.{uuid.uuid4().hex[:8]}.deleting")
        try:
            stored.folder.rename(trash)
        except PermissionError as exc:
            raise FeaError(f"study '{stored.id}' is in use and cannot be removed", code="study_busy",
                           hint="close programs that show its files, then retry") from exc
        shutil.rmtree(trash, ignore_errors=True)
        if trash.exists():
            log.warning("could not fully remove %s", trash)


def note_run(ws: Workspace, study_id: str, result_id: str, entry: Mapping[str, Any]) -> None:
    """Write down that a result was made from a study. A study that was deleted meanwhile is left alone."""
    folder = ws.study_dir(study_id)
    if not (folder / RECORD_NAME).is_file():
        return
    (folder / RUNS_DIR).mkdir(exist_ok=True)
    write_json(folder / RUNS_DIR / f"{result_id}.json", {"result_id": result_id, **entry})


def runs_of(ws: Workspace, stored: StoredStudy) -> list[dict[str, Any]]:
    """The results made from a study that are still stored, newest first."""
    folder = stored.folder / RUNS_DIR
    if not folder.is_dir():
        return []
    rows = []
    for path in folder.glob("*.json"):
        try:
            row = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        if isinstance(row, dict) and (ws.result_dir(str(row.get("result_id") or "-")) / "result.json").is_file():
            rows.append(row)
    return sorted(rows, key=lambda r: str(r.get("at") or ""), reverse=True)


def find_anywhere(study_id: str) -> tuple[Workspace, StoredStudy] | None:
    """A study by its id alone, looked for in the workspaces this process has served and in the default one.

    For the one place that has no workspace to look in: the engine asks a command whether a job needs the GPU
    with its arguments only. Ids are random, so the first workspace that holds the id is the right one.
    """
    import os

    from fea.core.config import settings

    with _SEEN_LOCK:
        roots = list(_SEEN)
    for extra in (os.environ.get("FEA_WORKSPACE"), settings().workspace):
        if extra and Path(extra).absolute() not in roots:
            roots.append(Path(extra).absolute())
    for root in roots:
        ws = Workspace(root)
        try:
            if is_id(study_id) and (ws.study_dir(study_id) / RECORD_NAME).is_file():
                folder = ws.study_dir(study_id)
                record = _read(folder / RECORD_NAME, study_id)
                return ws, StoredStudy(folder, record, _from_record(record, study_id))
        except FeaError:
            continue
    return None


# ----------------------------------------------------------------------------------- what a study holds
def pieces_text(spec: StudySpec) -> str:
    """What the study holds, in a few words: '1 material, 2 supports, 1 load'."""
    words = (("materials", "material"), ("supports", "support"), ("loads", "load"), ("thermal", "thermal condition"), ("contacts", "contact"),
             ("initial_velocity", "start velocity"), ("rigid_walls", "rigid wall"))
    parts = [counted(len(getattr(spec, name)), one, "start velocities" if name == "initial_velocity" else None) for name, one in words if getattr(spec, name)]
    if spec.general_contact is not None:
        parts.append("general contact")
    if spec.environment is not None:
        parts.append("a cooling environment")
    return ", ".join(parts) or "nothing yet"


def check_material_names(spec: StudySpec) -> None:
    """Refuse a library name that the material library does not have, naming the place."""
    from fea.core.materials import get_material

    for i, assignment in enumerate(spec.materials):
        if isinstance(assignment.material, str):
            try:
                get_material(assignment.material)
            except InputError as exc:
                raise InputError(f"materials[{i}]: {exc.message}", code="unknown_material",
                                 hint="materials.list shows the library; or give full properties (materials.check tests them)") from exc


def items_with_rules(spec: StudySpec) -> Iterator[tuple[str, str, Any]]:
    """``(path, list or part name, item)`` for everything in a study that can hold a rule for faces or bodies."""
    for name in ITEM_LISTS:
        for i, item in enumerate(getattr(spec, name)):
            yield f"{name}[{i}]", name, item
            if getattr(item, "edges", None) is not None:  # an edge is named by the two faces it lies between
                yield f"{name}[{i}].edges", EDGES, item.edges
    for i, item in enumerate(spec.mesh.refinements):
        yield f"mesh.refinements[{i}]", "refinements", item
    if spec.general_contact is not None:
        yield "general_contact", "general_contact", spec.general_contact
    if spec.environment is not None:
        yield "environment", "environment", spec.environment


def rule_path(path: str, part: str, field_name: str) -> str:
    """The path preflight uses for a rule: 'loads[0]', 'contacts[1].faces_a', 'environment.faces'."""
    return path if field_name in ("faces", "bodies") and part != "environment" else f"{path}.{field_name}"


# -------------------------------------------------------------------------------- settling the rules
@dataclass
class RuleProblem:
    path: str
    message: str
    hint: str = ""
    code: str = "selection_error"  # of the refusal: "face_name_rule" and "face_name_changed" tell a name that moved from one that is not there


@dataclass
class Resolution:
    """A study with its rules replaced by ids where they could be settled, and what could not be."""

    study: StudySpec
    problems: list[RuleProblem] = field(default_factory=list)  # rules that pick nothing, or something that is not there
    waiting: list[str] = field(default_factory=list)  # paths of rules that only the CAD shape can settle

    @property
    def complete(self) -> bool:
        return not self.problems and not self.waiting


def resolve(spec: StudySpec, model: GeometryModel, *, load_cad: bool = False) -> Resolution:
    """Settle every rule of a study against a geometry.

    A short command leaves ``load_cad`` off: a rule that needs the CAD shape (nearest face, some slanted
    extremes) is then listed under ``waiting`` and stays a rule. A job sets it, and OpenCascade is loaded when
    such a rule is met.
    """
    from fea.core.geometry import BodiesById, FacesById
    from fea.geometry.select import NEEDS_SHAPE_CODE, resolve_bodies

    out = Resolution(study=spec)

    def settled(path: str, part: str, item: Any) -> Any:
        update: dict[str, Any] = {}
        for name in (*FACE_FIELDS, "bodies"):
            rule = getattr(item, name, None)
            if rule is None or not hasattr(rule, "by"):
                continue
            try:
                update[name] = BodiesById(ids=resolve_bodies(model, rule)) if name == "bodies" else FacesById(ids=pick_faces(model, rule, load_cad=load_cad))
            except SelectionError as exc:
                where = rule_path(path, part, name)
                if exc.code == NEEDS_SHAPE_CODE:
                    out.waiting.append(where)
                else:
                    out.problems.append(RuleProblem(where, exc.message, exc.hint or "", exc.code))
        return item.model_copy(update=update) if update else item

    lists: dict[str, list[Any]] = {name: [] for name in (*ITEM_LISTS, "refinements")}
    alone: dict[str, Any] = {"environment": spec.environment, "general_contact": spec.general_contact}
    for path, part, item in items_with_rules(spec):
        if part in alone:
            alone[part] = settled(path, part, item)
        elif part == EDGES:  # comes right after the support it belongs to
            lists["supports"][-1] = lists["supports"][-1].model_copy(update={"edges": settled(path, part, item)})
        else:
            lists[part].append(settled(path, part, item))
    refinements = lists.pop("refinements")
    out.study = spec.model_copy(update={**lists, **alone, "mesh": spec.mesh.model_copy(update={"refinements": refinements})})
    return out


#: Longest time the process that reads the CAD shape may take (s); about 2 s for a small part.
SETTLE_TIMEOUT_S = 120.0
_SETTLE_MARK = "FEA-SETTLED:"  # starts the line with the answer; OpenCascade may print lines of its own


def resolve_apart(spec: StudySpec, model: GeometryModel, *, check_cancelled: Callable[[], None] | None = None) -> Resolution:
    """``resolve`` with the CAD shape, in a process of its own: a short command gets the answer and never loads OpenCascade."""
    from fea.engine.winjob import JobObject, spawn_in_job

    given = json.dumps({"study": spec.model_dump(mode="json"), "model": model.model_dump(mode="json")}).encode("utf-8")
    hint = "geometry.highlight with the same rule is a job that returns the face ids; put them into the study with study.update"
    deadline = time.monotonic() + SETTLE_TIMEOUT_S
    with JobObject() as held:  # ends the process with this one, and at an error or a cancel
        proc = spawn_in_job([sys.executable, "-P", "-c", "from fea.commands._studyio import _settle_main; _settle_main()"], held,
                            env={**os.environ, "FEA_GPU_DEVICE": "none"}, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                            creationflags=subprocess.CREATE_NO_WINDOW)
        message: bytes | None = given
        while True:
            try:
                said, trouble = proc.communicate(message, timeout=0.1)
                break
            except subprocess.TimeoutExpired:
                message = None  # it is on its way; the next call goes on with it
                if check_cancelled is not None:
                    check_cancelled()
                if time.monotonic() > deadline:
                    raise SelectionError(f"the CAD shape did not settle the rules within {SETTLE_TIMEOUT_S:g} s", code="needs_cad_shape", hint=hint) from None
    line = next((x for x in said.decode("utf-8", "replace").splitlines() if x.startswith(_SETTLE_MARK)), None)
    if proc.returncode != 0 or line is None:
        log.warning("the process that settles rules on the CAD shape failed (exit code %s): %s", proc.returncode, trouble.decode("utf-8", "replace")[-2000:])
        raise ToolMissingError("the CAD shape could not be read to settle the rules of the study", code="cad_shape_failed", hint=hint)
    answer = json.loads(line[len(_SETTLE_MARK):])
    return Resolution(study=StudySpec.model_validate(answer["study"]), problems=[RuleProblem(**p) for p in answer["problems"]], waiting=answer["waiting"])


def _settle_main() -> None:
    """The process of ``resolve_apart``: a study and a geometry record on standard input, the settled study on standard output."""
    from fea.core.geometry import GeometryModel

    given = json.loads(sys.stdin.buffer.read())
    found = resolve(StudySpec.model_validate(given["study"]), GeometryModel.model_validate(given["model"]), load_cad=True)
    answer = {"study": found.study.model_dump(mode="json"), "waiting": found.waiting,
              "problems": [asdict(p) for p in found.problems]}
    print(f"\n{_SETTLE_MARK}{json.dumps(answer)}", flush=True)


def unsettled_rules(spec: StudySpec) -> list[str]:
    """The fields of a study whose rule is not face or body ids yet, e.g. 'initial_velocity[0].bodies'."""
    return [f"{path}.{name}" for path, _part, item in items_with_rules(spec) for name in (*FACE_FIELDS, "bodies")
            if getattr(getattr(item, name, None), "by", "id") != "id"]


def require_resolved(found: Resolution) -> StudySpec:
    """The settled study, or one error that names every rule that could not be settled."""
    from fea.core.study import is_resolved

    if found.problems:
        lines = [f"{p.path}: {p.message}" for p in found.problems]
        raise SelectionError(clip(f"{counted(len(lines), 'rule')} of the study cannot be settled on the geometry: " + "; ".join(lines), 1500),
                             code="selection_error", hint=found.problems[0].hint or "geometry.faces lists the faces; geometry.highlight shows what a rule picks",
                             details={"problems": [asdict(p) for p in found.problems]})
    if found.waiting or not is_resolved(found.study):
        left = found.waiting or unsettled_rules(found.study) or ["a part of the study that this version does not settle"]
        raise SelectionError(f"these rules of the study were not settled: {listed(left)}", code="study_not_resolved",
                             hint="give the faces or bodies by id; geometry.highlight shows what a rule picks")
    return found.study


def faces_in_use(spec: StudySpec) -> dict[int, list[str]]:
    """Face id -> paths of the supports, loads, thermal conditions, contacts and cooling faces that name it by id."""
    used: dict[int, list[str]] = {}
    for path, part, item in items_with_rules(spec):
        if part in ("materials", "refinements"):
            continue
        for name in FACE_FIELDS:
            rule = getattr(item, name, None)
            if rule is not None and getattr(rule, "by", None) == "id":
                for face in rule.ids:
                    used.setdefault(int(face), []).append(rule_path(path, part, name))
    return used


# ----------------------------------------------------------------------------------------- materials
def material_map(spec: StudySpec, *, strict: bool, body_ids: Iterable[int] = ()) -> dict[int, Material]:
    """Body id -> material from the settled assignments of a study.

    Not strict (for a check): a name the library lacks is left out and the first assignment of a body counts, as
    preflight reads it; preflight reports both. Strict (for a run): each is an error, and so is a body of
    ``body_ids`` without a material, because the solver needs one definite material for every body.
    """
    from fea.core.materials import Material, get_material

    out: dict[int, Material] = {}
    for i, assignment in enumerate(spec.materials):
        if getattr(assignment.bodies, "by", None) != "id":
            continue  # a rule that could not be settled; reported with the rules
        try:
            material = assignment.material if isinstance(assignment.material, Material) else get_material(assignment.material)
        except InputError as exc:
            if strict:
                raise InputError(f"materials[{i}]: {exc.message}", code="unknown_material", hint="materials.list shows the library") from exc
            continue
        for body in assignment.bodies.ids:
            if int(body) in out:
                if strict:
                    raise InputError(f"body {body} has more than one material (materials[{i}] and an earlier one), so it is not clear which applies",
                                     code="material_overlap", hint="give each body one material: study.update with replace={'materials': [...]} puts a new list in place")
                continue
            out[int(body)] = material
    missing = sorted(int(b) for b in body_ids if int(b) not in out)
    if strict and missing:
        raise InputError(f"no material is assigned to body {listed(missing, 20)}", code="material_missing",
                         hint="study.update with add={'materials': [{'material': 'steel'}]} gives one material to all bodies; "
                              "{'bodies': {'by': 'id', 'ids': [2]}, 'material': ...} to one body")
    return out


# ------------------------------------------------------------------------------- what may block a run
@dataclass(frozen=True)
class Point:
    """Something that stands between a study and its run."""

    code: str
    text: str
    accept_with: str | None = None  # the argument of study.run that carries the owner's yes; None: nothing accepts it
    fix: str = ""  # what to do about it otherwise


def geometry_points(geometry: StoredGeometry) -> list[Point]:
    model = geometry.model
    if model.gate.passed:
        return []
    codes = ", ".join(dict.fromkeys(c.code for c in failed(model))) or "see geometry.gate"
    return [Point("geometry_failed", f"The geometry '{model.name}' failed its check ({codes}). A result on it can be wrong, and nothing in the result "
                                     "can show that.", ACCEPT_GEOMETRY, "repair the part in CAD and import it again; geometry.gate says why it failed")]


def part_statements(geometry: StoredGeometry) -> list[tuple[str, str]]:
    """What every answer about a part carries, as (sentence, who decided it): the limits looser than the default that it passed
    its check against, and what the import assumed about it (its unit, a check that did not finish)."""
    looser = gate_notes(geometry) if geometry.model.gate.passed else []  # a failed part is a point to settle, not a note
    rows = [(f"{n}. The owner approved those limits at import; say so with every result on this part", "owner") for n in looser]
    rows += [(n, "engine") for n in part_notes(geometry)[len(gate_notes(geometry)):]]
    return [(f"{text[:1].upper()}{text[1:].rstrip('.')}.", source) for text, source in rows]


def gate_note(geometry: StoredGeometry) -> str | None:
    """``part_statements`` in one text; None when there is nothing to say."""
    return " ".join(text for text, _ in part_statements(geometry)) or None


def meshes_of(ws: Workspace, geometry_id: str) -> list[StoredMesh]:
    """The stored meshes of a geometry, newest first. A record that cannot be read is skipped."""
    out = []
    for folder in mesh_folders(ws):
        try:
            mesh = open_mesh(ws, folder.name)
        except FeaError:
            continue
        if mesh.geometry_id == geometry_id:
            out.append(mesh)
    return out


def mesh_line(ws: Workspace, mesh: StoredMesh) -> str:
    """One mesh in a few words, for a list to choose from."""
    info = mesh_summary(ws, mesh)
    recipe = mesh.meta.get("recipe") or {}
    made = f"{mesh_name(recipe)} elements" if recipe.get("size") else f"{recipe.get('fidelity') or 'unknown'} fidelity"
    missed = size_note(ws, mesh) if recipe.get("size") else None
    if missed is not None and not missed.explained:  # mesh.info warns of it: the size is what was asked for, not what the mesh has
        made += " asked for and not made"
    return f"{mesh.id} ({made}, {info['counts'].elements:,} elements, {mesh.mesher}, usable: {info['usable']})"


def choose_mesh(ws: Workspace, geometry_id: str, mesh_id: str | None) -> StoredMesh:
    """The mesh a study runs on: the one named, or the only mesh of the study's geometry. Never a choice among several."""
    if mesh_id is not None:
        return open_mesh(ws, mesh_id)
    found = meshes_of(ws, geometry_id)
    if len(found) == 1:
        return found[0]
    if not found:
        raise InputError(f"geometry '{geometry_id}' has no mesh yet", code="no_mesh", hint=f"run mesh.generate with geometry_id='{geometry_id}', then pass its mesh_id")
    raise InputError(f"geometry '{geometry_id}' has {len(found)} meshes and none was named; the choice of mesh sets the accuracy and is the owner's",
                     code="mesh_not_chosen", hint="pass mesh_id; newest first: " + "; ".join(mesh_line(ws, m) for m in found[:6]))


def tetwild_signs(meta: Mapping[str, Any]) -> dict[int, str] | None:
    """The signs that a mesh of the fallback mesher is not the CAD part, by their number in the mesher's own list.

    1 the mesh surface is off the CAD surface, 2 part of the CAD surface is not in the mesh, 3 CAD faces without
    triangles, 4 the volume is out of bound. None when the record lacks the numbers these are told from.
    """
    try:
        distance, tagging, volume = meta["hausdorff"], meta["face_tagging"], meta["volume"]
        tolerance = float(meta["envelope_m"]) + float((meta.get("tessellation") or {})["deflection_m"])
        bodies = int((meta.get("counts") or {}).get("bodies") or 1)
        signs: dict[int, str] = {}
        if float(distance["mesh_to_cad_m"]) > tolerance:
            signs[1] = (f"the mesh surface lies up to {length_text(float(distance['mesh_to_cad_m']))} from any CAD surface (allowed: {length_text(tolerance)}): "
                        "the mesher invented surface there")
        if bodies == 1 and float(distance["cad_to_mesh_m"]) > tolerance:
            signs[2] = (f"part of the CAD surface is up to {length_text(float(distance['cad_to_mesh_m']))} from the mesh (allowed: {length_text(tolerance)}): "
                        "that part of the model is not in the mesh")
        if tagging.get("faces_without_triangles"):
            signs[3] = f"CAD face {ranges(tagging['faces_without_triangles'], 200)} has no mesh triangles, so nothing can be applied there"
        if volume.get("within_bound") is False:
            signs[4] = (f"the mesh volume differs from the CAD volume by {100 * float(volume['relative_difference']):+.3g} %, more than the "
                        f"{100 * float(volume['tolerance_bound_rel']):.3g} % the mesher's tolerance allows")
        return signs
    except (KeyError, TypeError, ValueError):
        return None


def mesh_points(ws: Workspace, mesh: StoredMesh, geometry_id: str, spec: StudySpec | None = None) -> list[Point]:
    """What the mesh record says against a run. ``spec`` (settled) lets a face without triangles count only when it is used."""
    if mesh.geometry_id != geometry_id:
        return [Point("mesh_of_other_geometry", f"Mesh '{mesh.id}' was made from geometry '{mesh.geometry_id}', and the study is on '{geometry_id}'.",
                      fix=f"use a mesh of the study's geometry (mesh.list with geometry_id='{geometry_id}'), or run mesh.generate on it")]
    info = mesh_summary(ws, mesh)
    if info["usable"] == "no":
        return [Point("mesh_not_usable", clip(info["verdict"], POINT_CHARS), fix="make another mesh with mesh.generate")]
    out: list[Point] = []
    if info["usable"] == "ask_owner":
        out.append(Point("mesh_needs_owner", clip(" ".join(info["ask_owner"]), POINT_CHARS), ACCEPT_MESH,
                         "mesh.info shows the mesh in full; another mesher or a repaired part may give a mesh that needs no yes"))
    if mesh.mesher != FTETWILD:
        return out
    signs = tetwild_signs(mesh.meta)
    if signs is None:
        if mesh.meta.get("warnings"):
            out.append(Point("mesh_not_the_part", "The fallback mesher left warnings and its record lacks the numbers to tell which: " +
                             clip(" ".join(str(w) for w in mesh.meta["warnings"]), POINT_CHARS - 100), ACCEPT_MESH_SIGNS, "run mesh.generate again"))
        return out
    serious = [signs[n] for n in (1, 2, 4) if n in signs]
    if serious:
        out.append(Point("mesh_not_the_part", clip("Signs that this mesh is not the CAD part: " + "; ".join(serious) + ".", POINT_CHARS), ACCEPT_MESH_SIGNS,
                         "compare the mesh with the part (mesh.render); repair the part in CAD when the geometry check failed"))
    if 3 in signs and spec is not None:
        missing = {int(f) for f in mesh.meta["face_tagging"]["faces_without_triangles"]}
        hit = {face: paths for face, paths in faces_in_use(spec).items() if face in missing}
        if hit:
            where = "; ".join(f"face {face} ({', '.join(paths)})" for face, paths in sorted(hit.items())[:8])
            out.append(Point("mesh_face_missing", clip(f"The study uses faces that have no triangles in this mesh, so nothing can be applied there: {where}.", POINT_CHARS),
                             fix="choose other faces, or make a mesh that keeps these faces (a smaller size, or the Gmsh mesher)"))
    return out


_POINT_ERRORS: dict[str, type[FeaError]] = {"geometry_failed": GateFailure, "mesh_of_other_geometry": InputError}


def settle_points(points: Sequence[Point], accepted: Mapping[str, bool]) -> list[Point]:
    """Refuse a run that something blocks; return the points that the owner accepted, to be written into the result."""
    blocking = [p for p in points if p.accept_with is None]
    asking = [p for p in points if p.accept_with is not None and not accepted.get(p.accept_with)]
    details = {"points": [{"code": p.code, "text": p.text, "accept_with": p.accept_with, "fix": p.fix} for p in [*blocking, *asking]]}
    if blocking:
        first = blocking[0]
        more = f" ({counted(len(blocking) + len(asking) - 1, 'more point')}: see details)" if len(blocking) + len(asking) > 1 else ""
        raise _POINT_ERRORS.get(first.code, MeshError)(first.text + more, code=first.code, hint=first.fix, details=details)
    if asking:
        first = asking[0]
        flags = ", ".join(f"{name}=true" for name in dict.fromkeys(p.accept_with for p in asking))
        text = first.text if len(asking) == 1 else f"{len(asking)} points need the owner's yes: " + " ".join(f"({i + 1}) {p.text}" for i, p in enumerate(asking))
        code = "geometry_gate_failed" if first.code == "geometry_failed" else first.code
        raise _POINT_ERRORS.get(first.code, MeshError)(
            clip(text, 1800), code=code, details=details,
            hint=f"{first.fix}. Only when the owner has read {'this' if len(asking) == 1 else 'these'} and says yes: {flags}")
    return [p for p in points if p.accept_with is not None]


# ---------------------------------------------------------------------------------- which solver, where
@dataclass(frozen=True)
class SolverChoice:
    backend: str
    status: str  # yes, no or pending
    reason: str
    code: str | None = None
    hint: str | None = None
    passed_over: tuple[str, ...] = ()


def auto_order(spec: StudySpec) -> tuple[str, ...]:
    """The backends the runner tries, in its order, when the study's backend is 'auto' (read from the runner's own tables)."""
    from fea.studies import run as runner

    study_type = StudyType(spec.type)
    order = getattr(runner, "AUTO_BACKEND", {}).get(study_type) or tuple(getattr(runner, "BACKENDS", ("inhouse", "ccx")))
    if spec.transient is not None and spec.transient.scheme == "explicit":
        order = getattr(runner, "AUTO_BACKEND_EXPLICIT", {}).get(study_type, order)
    return tuple(order)


def solver_choice(spec: StudySpec, mesh: Any = None, materials: Mapping[int, Material] | None = None) -> SolverChoice:
    """The backend ``fea.studies.run.run_study`` would use for a settled study, from its own table of what is supported."""
    from fea.studies import run as runner

    study_type = StudyType(spec.type)
    table = runner.supported(spec, mesh, materials)[study_type.value]
    asked = spec.solver.backend
    if asked != "auto":
        cell = table[asked]
        return SolverChoice(asked, cell.status, cell.reason, cell.code, cell.hint)
    order = [name for name in auto_order(spec) if name in table] or list(table)
    passed: list[str] = []
    for name in order:
        cell = table[name]
        if cell.status == "yes":
            return SolverChoice(name, cell.status, cell.reason, passed_over=tuple(passed))
        passed.append(f"'{name}': {cell.reason}")
    cell = table[order[0]]
    return SolverChoice(order[0], cell.status, cell.reason, cell.code, cell.hint, tuple(passed[1:]))


def free_unknowns(mesh: StoredMesh, study: StudySpec) -> int:
    """The unknowns that the supports of a settled study leave free on a stored mesh, counted by the code the run uses.

    The in-house runner solves the system without the held unknowns, and the size of that system decides where it is
    solved. No record holds the count, so this reads the mesh arrays (NumPy and h5py; no heavy package). A thermal
    study counts the nodes without a fixed temperature. Raises what the run would raise for supports that contradict
    each other or a rule that is not settled.
    """
    from fea.core.mesh import Mesh

    arrays = Mesh.load(mesh.folder / ARRAYS_NAME)
    if StudyType(study.type) in ONE_UNKNOWN_PER_NODE:
        import numpy as np

        from fea.fem.loads import selector_ids

        held = [arrays.face_nodes(selector_ids(c.faces, f"thermal[{i}]")) for i, c in enumerate(study.thermal) if c.kind == "fixed_temperature"]
        return int(arrays.n_nodes - (np.unique(np.concatenate(held)).size if held else 0))
    from fea.fem.constraints import build_constraints

    return int(build_constraints(arrays, study, require_restraint=False).n_free)


def gpu_plan(spec: StudySpec, n_nodes: int, n_elements: int, backend: str, free: Callable[[], int] | None = None) -> tuple[bool | None, str]:
    """Whether a run of this study on a mesh of this size would compute on the GPU, and why: the runner's own rule.

    The runner picks the solver by the unknowns that the supports leave free. ``free`` counts them (``free_unknowns``) and
    is asked only where the answer depends on it: enough unknowns in all, and too few elements for the GPU to assemble
    the matrices anyway. Without it, or when it cannot count, the first value is None: the CPU or the GPU, said with
    the reason. Never 'on the GPU' from the unknowns before the supports alone.
    """
    from fea.core.config import settings

    solver = spec.solver
    if backend != "inhouse":
        return False, "CalculiX computes on the CPU"
    if solver.device == "cpu":
        return False, "the study's solver.device is 'cpu'"
    if settings().gpu_device is None:
        return False, "GPU use is switched off here (gpu_device is 'none')"
    if solver.device == "gpu":
        return True, "the study's solver.device is 'gpu'"
    study_type = StudyType(spec.type)
    unknowns = n_nodes * (1 if study_type in ONE_UNKNOWN_PER_NODE else 3)
    if study_type in EXPLICIT_TYPES:
        return True, "the explicit dynamics engine computes on the GPU"
    try:
        from fea.studies import inhouse

        defaults, gpu_solvers = dict(inhouse.EXTRA_DEFAULTS), frozenset(inhouse.GPU_BACKENDS)
        small, solve_from, assemble_from = (int(solver.extra.get(key, defaults[key])) for key in ("small_system_dofs", "gpu_solve_min_dofs", "gpu_assembly_min_elements"))
        solve_from = max(solve_from, small + 1)  # a system of at most 'small_system_dofs' unknowns is solved on the CPU whatever the other size says
        if study_type is StudyType.NONLINEAR_STATIC:  # its own solver chain; its elements go to the GPU too, with nothing to choose here
            from fea.nonlinear import linsolve

            solve_from, assemble_from = int(linsolve.GPU_MIN_DOF) + 1, None  # it takes a system above that size to a usable GPU
            if solver.linear_solver not in (None, "auto", *gpu_solvers):
                return False, f"the linear solver '{solver.linear_solver}' runs on the CPU"
    except (ImportError, AttributeError, KeyError, TypeError, ValueError):
        return False, "the sizes from which the in-house runner uses the GPU could not be read"
    if solver.linear_solver in gpu_solvers:
        return True, f"the linear solver '{solver.linear_solver}' runs on the GPU"
    if assemble_from is not None and n_elements >= assemble_from:
        return True, f"{n_elements:,} elements, and matrices are assembled on the GPU from {assemble_from:,}"
    rule = "the nonlinear solver uses the GPU" if assemble_from is None else "the GPU solver is tried"
    if unknowns >= solve_from and (assemble_from is None or solver.linear_solver is None):
        # The run counts the unknowns that the supports leave free, and so does this.
        left, why = None, "they are counted on the mesh, at the run"
        if free is not None:
            try:
                left = int(free())
            except Exception as exc:  # noqa: BLE001 - whatever stops the count, the answer is 'not known', never a guess
                why = f"they could not be counted here ({clip(str(exc), 160)})"
        if left is None:
            return None, (f"{unknowns:,} unknowns before the supports hold some. The run decides by those left free ({rule} from {solve_from:,}), and {why}: "
                          "it may be the CPU or the GPU")
        if left >= solve_from:
            return True, f"{left:,} unknowns left free by the supports (of {unknowns:,}), and {rule} from {solve_from:,}"
        return False, f"{left:,} unknowns left free by the supports (of {unknowns:,}): below the {solve_from:,} from which {rule}"
    if assemble_from is None:
        return False, f"{unknowns:,} unknowns: below the {solve_from:,} from which the nonlinear solver uses the GPU"
    return False, f"{unknowns:,} unknowns and {n_elements:,} elements: below the sizes from which the GPU is used ({solve_from:,} unknowns, {assemble_from:,} elements)"


def mesh_size(mesh: StoredMesh) -> tuple[int, int]:
    """(nodes, elements) of a stored mesh, from its record."""
    counts = mesh.meta.get("counts") or {}
    return int(counts.get("nodes") or 0), int(counts.get("tets") or 0)


def backend_of_run(ws: Workspace, spec: StudySpec) -> str:
    """The backend a run of a stored study with solver.backend 'auto' would use, told from the records: the choice of the runner
    for the study with its rules settled as far as the records go. The first of the runner's order where that cannot be told."""
    try:
        return solver_choice(resolve(spec, open_geometry(ws, spec.geometry_id).model, load_cad=False).study).backend
    except Exception as exc:  # noqa: BLE001 - a lane is being chosen: the run itself reports what is wrong
        log.debug("could not tell which backend study '%s' would run on: %s", spec.name, exc)
        return auto_order(spec)[0]


def wants_gpu(study_id: str, mesh_id: str | None, *, both_solvers: bool = False) -> bool:
    """Whether a run of a stored study may use the GPU, told from the study id and mesh id alone. False when the records cannot be read.

    A lane is chosen with this before the job starts, from records only. Where only the count of the free unknowns
    decides (``gpu_plan`` answers None), the job takes the GPU lane: a run that uses the card outside it would be worse.
    ``both_solvers``: the run solves with CalculiX and with the in-house solver, so it needs what the latter needs.
    """
    try:
        found = find_anywhere(study_id)
        if found is None:
            return False
        ws, stored = found
        spec = stored.spec
        if spec.solver.device == "cpu" or not spec.geometry_id:
            return False
        mesh = choose_mesh(ws, spec.geometry_id, mesh_id)
        backend = "inhouse" if both_solvers else spec.solver.backend
        if backend == "auto":  # the one the runner would take, which need not be the first of its order; CalculiX never needs the card
            backend = backend_of_run(ws, spec)
        return gpu_plan(spec, *mesh_size(mesh), backend)[0] is not False
    except Exception as exc:  # noqa: BLE001 - a lane is being chosen: the run itself reports what is wrong
        log.debug("could not tell whether study %s needs the GPU: %s", study_id, exc)
        return False


# ------------------------------------------------------------------------------- jobs that still need something
#: Jobs of one state that are looked at when something is about to be deleted.
LIVE_JOBS_READ = 1_000


def jobs_on(ws: Workspace, *, geometry_id: str | None = None, mesh_id: str | None = None, study_id: str | None = None) -> list[dict[str, str]]:
    """The queued and running jobs that work on a geometry, on a mesh or on a study: job id, command, state and what it works on.

    A job counts when its arguments name the item, and a ``study.run`` when its study is on the geometry or it would
    take the mesh. A job that deletes something needs nothing: it must not stand in its own way when a delete is
    submitted as a job. Read from the catalog of the engine service; jobs of an in-process engine live in its memory
    and are not seen.
    """
    if not ws.catalog_path.is_file():
        return []
    from fea.engine.store import Catalog

    with Catalog(ws) as catalog:  # queued before running: a job that starts between the two reads is seen in the first
        live = {job.id: job for state in ("queued", "running") for job in catalog.list_jobs(state=state, limit=LIVE_JOBS_READ)}
    found = []
    for job in live.values():
        if job.command.endswith(".delete"):
            continue
        geometries, meshes = {job.args.get("geometry_id")}, {job.args.get("mesh_id")}
        its_study = job.args.get("study_id")
        if its_study:
            try:
                spec = open_study(ws, str(its_study)).spec
                geometries.add(spec.geometry_id)
                if job.command == "study.run" and not job.args.get("mesh_id") and spec.geometry_id:
                    meshes.add(choose_mesh(ws, spec.geometry_id, None).id)
            except FeaError:
                pass  # its study or its mesh is gone or not settled: the job itself says so
        if (geometry_id is not None and geometry_id in geometries) or (mesh_id is not None and mesh_id in meshes) or (study_id is not None and study_id == its_study):
            found.append({"job_id": job.id, "command": job.command, "state": job.state, "on": str(its_study or job.args.get("mesh_id") or job.args.get("geometry_id"))})
    return found


def refuse_while_in_use(ws: Workspace, *, geometry_id: str | None = None, mesh_id: str | None = None, study_id: str | None = None) -> None:
    """Refuse to delete a geometry, a mesh or a study that a queued or running job still needs."""
    jobs = jobs_on(ws, geometry_id=geometry_id, mesh_id=mesh_id, study_id=study_id)
    if not jobs:
        return
    item = f"geometry '{geometry_id}'" if geometry_id is not None else f"mesh '{mesh_id}'" if mesh_id is not None else f"study '{study_id}'"
    rows = [f"{j['job_id']} ({j['command']} on {j['on']}, {j['state']})" for j in jobs]
    raise InputError(f"nothing was deleted: {counted(len(jobs), 'job')} still need{'s' if len(jobs) == 1 else ''} {item}: {listed(rows, 5)}", code="in_use_by_job",
                     hint="wait for the job to end, or cancel it, then delete", details={"jobs": jobs[:50]})


def geometry_of(ws: Workspace, spec: StudySpec) -> StoredGeometry:
    """The stored geometry of a study; a study without one, or with one that is gone, is an error that says what to do."""
    if not spec.geometry_id:
        raise InputError(f"the study '{spec.name}' names no geometry", code="study_without_geometry",
                         hint="study.update with geometry_id=... (geometry.list shows the imported ones)")
    return open_geometry(ws, spec.geometry_id)
