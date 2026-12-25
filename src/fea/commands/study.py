"""Study commands: keep studies, change them in typed pieces, check them, and run them as jobs.

A study is its own record in the workspace and is stored as it was written: a rule that picks faces or bodies stays a
rule until the study is checked, drawn or run. Every change is validated against the study contract and kept as a
revision, so two states can be compared in words.

``study.check`` is the answer to read before a run: whether the study can run and why not, the study in plain language,
every assumption, the checks, and the solver that would be used. ``study.run`` is the job. It refuses a geometry that
failed its check, a mesh that needs the owner's yes, and a failing check, unless the call itself carries the owner's
decision; whatever was accepted is written into the result.

The short commands read JSON records only, with one exception: where only the number of unknowns that the supports leave
free tells whether a run would compute on the CPU or the GPU, study.check counts them on the arrays of the mesh, as the
run does (NumPy and h5py, no heavy package). The job loads the mesh, the CAD shape when a rule needs it, and the solvers,
all inside the handler.
"""

from __future__ import annotations

import inspect
import json
import logging
import re
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from fea.commands import _studyio as store
from fea.commands._geometryio import clip, counted
from fea.commands._geometryio import find_folder as geometry_folder
from fea.commands._resultio import js, listed
from fea.core.errors import FeaError, InputError, JobCancelled, NotFoundError, NotSupportedError
from fea.core.study import (
    Amplitude,
    BucklingOptions,
    Contact,
    CoolingEnvironment,
    GeneralContact,
    InitialVelocity,
    Load,
    MaterialAssignment,
    MeshRecipe,
    ModalOptions,
    NonlinearOptions,
    RigidWall,
    SolverOptions,
    StudySpec,
    StudyType,
    Support,
    ThermalCondition,
    ThermalOptions,
    TransientOptions,
)
from fea.core.units import Temperature
from fea.engine.registry import Context, command

log = logging.getLogger(__name__)

# ------------------------------------------------------------ named constants (the owner may change them)
#: Rows of study.list in one answer.
LIST_DEFAULT, LIST_MAX = 50, 200
#: Characters of the study itself in study.get; longer lists are cut and read in parts.
GET_CHARS = 8_000
#: Revisions and results that study.get lists, newest first.
REVISIONS_LISTED, RESULTS_LISTED = 10, 10
#: Changes that an answer puts into words, and the characters they may take.
CHANGES_LISTED, CHANGES_CHARS = 40, 5_000
#: Characters for each part of study.check, so that the whole answer stays below about 10,000.
BLOCKED_CHARS, ASK_CHARS, DESCRIPTION_CHARS, FINDINGS_CHARS, ASSUMPTIONS_CHARS = 2_200, 1_500, 2_000, 1_800, 1_600
#: Characters of the one part that study.check returns in full when 'detail' asks for it.
DETAIL_CHARS = 8_000
#: Parts of the progress of study.run: preparing, solving, storing.
SOLVE_FROM, SOLVE_TO = 0.08, 0.92
#: An earlier result enters the mesh series of a run only when its elements are at least this much larger than those of this run and
#: of the next finer mesh of the series. The size is the cube root of the volume per element, so the counts differ by this number
#: cubed, about 2.2. The confidence card makes no convergence band from meshes that are closer (fea.studies.gates: min_refinement_ratio).
SERIES_SIZE_RATIO = 1.3
#: Findings of the checks before a run that are written onto the stored result as well: what was given and did nothing.
#: The mesh settings only where the card's own row does not name each of them (a written default is known to the study record alone).
KEPT_WITH_RESULT = ("amplitude_unused", "mesh_settings_not_used")
#: Findings before a run about a setting that is not used. Once the run knows, the card says the same in one row of this name.
SETTING_FINDINGS, CARD_UNUSED = ("setting_not_used", "mesh_settings_not_used"), "settings_not_used"
#: Warnings and headline rows that study.run puts in its answer.
WARNINGS_LISTED, WARNING_CHARS, HEADLINE_ROWS = 6, 420, 12
#: Room for the warnings that study.create and study.update relay at once.
WARNINGS_NOW_CHARS, WARNING_NOW_CHARS = 2400, 700
#: Modes or load factors named in the answer of study.run.
VALUES_LISTED = 6
#: Characters of the method behind an error band in the answer of study.run. A longer text ends at its last whole sentence
#: within them; a first sentence that is longer still is kept whole.
METHOD_CHARS = 200
#: The largest stress counts as held by yielding when it is within this share of the limit that yielding sets for a body.
AT_YIELD_LIMIT = 0.01
#: A component of the total reaction below this share of the largest one is written as 0 in the answer of study.run.
REACTION_ZERO = 1e-6

#: The lists of a study that hold items, and the option groups, by the names the contract gives them.
LISTS = ("materials", "supports", "loads", "thermal", "contacts", "amplitudes", "assumptions", "initial_velocity", "rigid_walls")
GROUPS = ("solver", "modal", "buckling", "nonlinear", "transient", "thermal_options", "environment", "mesh")
#: Parts that 'remove' may name without an index: an optional part goes, an option group returns to its defaults.
REMOVABLE = ("environment", "transient", "temperature_from", "general_contact", "geometry_id", "reference_temperature", "solver", "modal", "buckling", "nonlinear",
             "thermal_options", "mesh", *LISTS)
_PATH = re.compile(r"([a-z_]+)(?:\[(\d+)\])?")

STUDY_ID_DOC = "Study id, e.g. 'study_3f9a1c2b7d'. study.list shows the stored ones."
RULE_DOC = ("Faces and bodies are picked by a rule, kept as written: {'by': 'id', 'ids': [3]}, {'by': 'name', 'names': ['load']}, "
            "{'by': 'extreme', 'direction': [0, 0, 1]}, {'by': 'plane', ...}, {'by': 'cylinder', ...}, {'by': 'box', ...}, {'by': 'nearest', ...}; "
            "bodies also {'by': 'all'}. A face name can carry 'rule', a rule by geometry that must pick the same faces, or the name is refused. "
            "geometry.highlight shows what a rule picks.")


class Args(BaseModel):
    model_config = ConfigDict(extra="forbid")


class StudyArgs(Args):
    study_id: str = Field(description=STUDY_ID_DOC)


class StudyBrief(BaseModel):
    """A study in one line."""

    study_id: str
    revision: int = Field(description="Number of the current state; every change adds one.")
    name: str
    type: str
    geometry_id: str | None
    holds: str = Field(description="What the study holds, e.g. '1 material, 2 supports, 1 load'.")
    updated: str = Field(description="When it was last changed (ISO 8601, UTC).")


def _brief(stored: store.StoredStudy) -> dict[str, Any]:
    spec = stored.spec
    return {"study_id": stored.id, "revision": stored.revision, "name": spec.name, "type": StudyType(spec.type).value, "geometry_id": spec.geometry_id,
            "holds": store.pieces_text(spec), "updated": stored.updated}


def _chars(value: Any) -> int:
    return len(json.dumps(value, ensure_ascii=False, separators=(",", ":")))


def _fit(rows: Sequence[Any], room: int) -> list[Any]:
    """The first rows that fit in ``room`` characters of JSON (always at least one when there is one)."""
    out: list[Any] = []
    for row in rows:
        room -= _chars(row.model_dump(mode="json") if isinstance(row, BaseModel) else row) + 1
        if out and room < 0:
            break
        out.append(row)
    return out


def _fit_texts(texts: Sequence[str], room: int) -> list[str]:
    out: list[str] = []
    for text in texts:
        room -= len(text) + 3
        if out and room < 0:
            break
        out.append(text)
    return out


def _check_geometry(ws: Any, geometry_id: str | None) -> None:
    """A geometry id that a study is given must name a stored geometry."""
    if geometry_id is not None:
        store.open_geometry(ws, geometry_id)


def _next(rule_problems: Sequence[str], step: str) -> str:
    """What to do next: a rule that picks nothing comes first, because a run refuses it."""
    if not rule_problems:
        return step
    return (f"First correct what rule_problems names with study.update: a run refuses {'it' if len(rule_problems) == 1 else 'them'}. geometry.faces lists the "
            f"faces, geometry.highlight shows what a rule picks. Then: {step}")


def _rule_problems(ws: Any, spec: StudySpec) -> list[str]:
    """Rules of the study that pick nothing on its geometry as it is now, in words. Cheap: it reads the geometry record only."""
    if not spec.geometry_id:
        return []
    try:
        found = store.resolve(spec, store.open_geometry(ws, spec.geometry_id).model)
    except FeaError as exc:
        return [f"The geometry '{spec.geometry_id}' cannot be read: {exc.message}"]
    return [clip(f"{p.path}: {p.message}" + (f" ({p.hint})" if p.hint else ""), 400) for p in found.problems]


RULE_PROBLEMS_DOC = "Rules of the study that pick nothing on the geometry as it is now. Empty: every rule that could be tried picks something."
WARNINGS_DOC = ("What the checks that can be made now find in the study as written: values that look like a slip in a unit or a size, and, marked "
                "'Blocks a run', pieces that contradict each other. A bare number is in SI units, so a temperature of 25 is 25 K: write '25 degC'. "
                "Correct each or confirm it with the owner; study.check has every check.")
#: Failing checks about what a study does not hold yet. While a study is put together they are no news; study.check reports them.
NOT_THERE_YET = ("material_missing",)


def _solver_settings(spec: StudySpec) -> bool:
    """Whether the study sets anything of its solver, so that the size of the mesh can matter to what is said of it."""
    return spec.solver != SolverOptions()


#: Settings of a mesh recipe that say nothing about the mesh itself.
_NOT_THE_MESH = ("threads",)


def _recipe_differences(own: StudySpec, made: StudySpec, written: Sequence[str]) -> list[str]:
    """The mesh settings of a study that are not those a mesh was made with, in words; both studies have their rules settled."""
    out = []
    for name in written:
        mine, its = getattr(own.mesh, name), getattr(made.mesh, name)
        if name == "refinements":  # by the faces they pick, however the rule was written
            mine, its = (sorted((sorted(r.faces.ids) if getattr(r.faces, "by", None) == "id" else [r.faces.model_dump_json()], r.size) for r in rows) for rows in (mine, its))
        if mine != its:
            out.append("local sizes on faces (mesh.refinements)" if name == "refinements" else "sizes around points (mesh.point_sizes)" if name == "point_sizes" else
                       f"mesh.{name} = {mine!r} (the mesh: {its!r})")
    return out


def _mesh_settings_finding(ws: Any, spec: StudySpec, model: Any, mesh_record: Any = None, written: Sequence[str] | None = None) -> Any:
    """The mesh settings written in a study when the mesh of a run was made with others: a run never makes a mesh, so they would do nothing.

    Without ``mesh_record`` the stored meshes of the part are asked; one that was made this way is enough. ``written`` names
    the settings the caller gave; None: those that are not at their default. Returns a ``PreflightCheck`` or None."""
    from fea.studies.preflight import PreflightCheck

    defaults = type(spec.mesh)()
    written = [n for n in type(spec.mesh).model_fields if n not in _NOT_THE_MESH and (getattr(spec.mesh, n) != getattr(defaults, n) if written is None else n in written)]
    if not written or not spec.geometry_id:
        return None
    records = [mesh_record] if mesh_record is not None else store.meshes_of(ws, spec.geometry_id)

    def settled(study: StudySpec) -> StudySpec:
        return _settle(study, model, load_cad=False).study if model is not None else study

    own = settled(spec)
    apart = [_recipe_differences(own, settled(_with_mesh_recipe(spec, m)), written) for m in records]
    if records and not all(apart):
        return None
    if len(records) == 1:
        text = (f"The study asks for a mesh that is not the one a run uses: {'; '.join(apart[0])}. A run takes the stored mesh '{records[0].id}' as it is and never "
                "makes one, so these settings are not used.")
    else:
        text = (f"The study has mesh settings of its own ({', '.join('mesh.' + n for n in written)}), and {'no stored mesh of the part was made with them' if records else 'the part has no mesh yet'}. "
                "A run takes a stored mesh and never makes one, so by themselves they are not used.")
    return PreflightCheck(name="mesh_settings_not_used", status="warn", message=text, subject=f"mesh.{written[0]}", kind="gate",
                          hint="To use them, give them to mesh.generate and run on the mesh it makes. If the stored mesh is the one meant, take them out with study.update "
                               "remove=['mesh'], or go on: the result states how that mesh was made.")


def _size_finding(ws: Any, mesh_record: Any) -> Any:
    """The warning of mesh.info about a mesh whose elements do not have the size that was asked for, as a finding of the checks
    before a run; None when the size was reached or the part and the recipe explain it. Returns a ``PreflightCheck``."""
    from fea.commands._meshio import size_note
    from fea.studies.preflight import PreflightCheck

    try:
        missed = size_note(ws, mesh_record)
    except Exception as exc:  # noqa: BLE001 - a record of another version: the checks of the study go on without this one
        log.warning("the element size of mesh %s could not be judged: %s", mesh_record.id, exc)
        return None
    if missed is None or missed.explained:
        return None
    return PreflightCheck(name="mesh_size_missed", status="warn", message=f"Mesh '{mesh_record.id}': {missed.text}", subject="mesh", kind="gate",
                          hint="mesh.info describes the mesh as it is. A result on it is a result of this mesh, not of one with the size that was asked for.")


def _warnings_now(ws: Any, spec: StudySpec, mesh_written: Sequence[str] | None = None) -> list[str]:
    """What the preflight checks find in a study as it was just written, in their own words.

    Warnings, and the failing checks that name a piece of the study (two supports that contradict each other, an amplitude
    whose times run backwards). The checks that fail only because the study is not finished (no supports yet, no loads yet)
    are study.check's to report, and the ones this module says in its own words are in 'rule_problems'."""
    model, note = None, None
    if spec.geometry_id:
        try:
            geometry = store.open_geometry(ws, spec.geometry_id)
            model, note = geometry.model, store.gate_note(geometry)
        except FeaError:
            model = None
    sources: list[str] = []
    try:
        takes = spec.temperature_from or any(load.kind == "temperature_result" for load in spec.loads)
        meshes = store.meshes_of(ws, spec.geometry_id) if spec.geometry_id and (takes or _solver_settings(spec)) else []
        only = meshes[0] if len(meshes) == 1 else None  # the only mesh is the one a run would use
        sources = [clip(f"Blocks a run: {b.text} {b.fix[:1].upper()}{b.fix[1:]}.", WARNING_NOW_CHARS) for b in _temperature_blockers(ws, spec, only)] if takes else []
        study = _settle(spec, model, load_cad=False).study if model is not None else spec
        nodes = store.mesh_size(only)[0] if only is not None and _solver_settings(spec) else None
        found = [c for c in _checks_of(study, geometry=model, mesh_nodes=nodes) if c.name not in _OWN_WORDS]
        found += [c for c in (_mesh_settings_finding(ws, spec, model, written=mesh_written),) if c is not None]
    except Exception as exc:  # noqa: BLE001 - the study is stored already; a fault in the checks must not look like a failed change
        if isinstance(exc, FeaError) and exc.code == "check_failed":  # a value the checks cannot read: study.check blocks on it
            return [*sources, clip(f"Blocks a run: {exc.message}. {exc.hint[:1].upper()}{exc.hint[1:]}.", WARNING_NOW_CHARS)]
        log.warning("preflight could not check study '%s': %s", spec.name, exc)
        return [*sources, f"The checks could not be made now ({clip(str(exc), 200)}); study.check makes them before a run."]
    wrong = [c for c in found if c.status == "fail" and c.subject and c.name not in (*NOT_THERE_YET, *_SELECTION_CHECKS) and not c.name.endswith("_present")]
    texts = sources + [clip(f"Blocks a run: {c.message} {c.hint}".strip(), WARNING_NOW_CHARS) for c in wrong]
    texts += [clip(f"{c.message} {c.hint}".strip(), WARNING_NOW_CHARS) for c in found if c.status == "warn"]
    shown = _fit_texts(texts, WARNINGS_NOW_CHARS)
    if len(shown) < len(texts):
        shown.append(f"{counted(len(texts) - len(shown), 'more finding')}: study.check lists them.")
    return [*shown, note] if note else shown


# =============================================================================================== create
class CreateArgs(Args):
    name: str | None = Field(None, min_length=1, max_length=200, description="Name of the study, as the owner would call it. Needed unless 'study' has it.")
    type: StudyType | None = Field(None, description=(
        "What is solved: static (stress under loads), modal (natural frequencies), buckling, thermal (temperatures), thermal_stress, "
        "nonlinear_static (large deflection, plasticity), quasi_static and dynamic (events in time; they need 'transient'), electronics_cooling. "
        "Needed unless 'study' has it."))
    geometry_id: str | None = Field(None, description="The imported part this study is about (geometry.list). It can be set later with study.update.")
    material: str | None = Field(None, description="One library material for every body, e.g. 'aluminum_6061_t6' (materials.list). More than one material: study.update.")
    transient: TransientOptions | None = Field(None, description="Time options; a quasi_static or dynamic study needs them from the start, at least {'duration': '5 ms'}.")
    study: dict[str, Any] | None = Field(None, description=(
        "A whole study as JSON in the study contract, for example the 'study' that study.get returned or one written by hand. "
        "Its fields are those of study.update, where each is described: solver, nonlinear, mesh and the other option groups directly, "
        "and the lists of its 'add' (materials, supports, loads, thermal, contacts ...). "
        "The other arguments, when given, replace its name, type, geometry and time options."))
    note: str = Field("", max_length=500, description="Why, in a few words; kept with the revision.")

    @model_validator(mode="after")
    def _enough(self):
        if self.study is None and (self.name is None or self.type is None):
            raise ValueError("give 'name' and 'type', or a whole 'study'")
        if self.study is not None and self.material is not None:
            raise ValueError("'material' cannot be combined with 'study': the study carries its own materials")
        return self


class CreateOutput(StudyBrief):
    rule_problems: list[str] = Field(description=RULE_PROBLEMS_DOC)
    warnings: list[str] = Field(description=WARNINGS_DOC)
    next: str = Field(description="What to do next.")


@command("study.create", summary="Start a study of a part: name, type, geometry and one material; the rest is added with study.update.",
         input=CreateArgs, output=CreateOutput, read_only=False, destructive=False, tags=("study",))
def create(ctx: Context, args: CreateArgs) -> CreateOutput:
    """A study starts almost empty. Add supports, loads, thermal conditions and contacts with study.update, look at it with
    setup.render, then ask study.check whether it can run. Nothing is solved here."""
    ws = ctx.workspace
    if args.study is not None:
        data = dict(args.study)
        for key, value in (("name", args.name), ("type", args.type.value if args.type else None), ("geometry_id", args.geometry_id),
                           ("transient", args.transient.model_dump(mode="json") if args.transient else None)):
            if value is not None:
                data[key] = value
        data.setdefault("materials", [])
    else:
        data = {"name": args.name, "type": args.type.value, "geometry_id": args.geometry_id,
                "materials": [{"material": args.material}] if args.material else []}
        if args.transient is not None:
            data["transient"] = args.transient.model_dump(mode="json")
    spec = store.parse_study(data, "study.create")
    store.check_material_names(spec)
    _check_geometry(ws, spec.geometry_id)
    mesh_written = [str(k) for k, v in data["mesh"].items() if v is not None] if isinstance(data.get("mesh"), dict) else None  # also a setting given at its default
    stored = store.new_study(ws, spec, change="created", note=args.note, mesh_written=mesh_written)
    problems = _rule_problems(ws, spec)
    missing = [word for word, there in (("a geometry", spec.geometry_id), ("a material", spec.materials)) if not there]
    step = f"study.update adds {' and '.join(missing)}, then supports and loads" if missing else "study.update adds supports, loads and other conditions"
    return CreateOutput(**_brief(stored), rule_problems=problems, warnings=_warnings_now(ws, spec, mesh_written),
                        next=_next(problems, f"{step}; setup.render shows the study on the part; study.check says whether it can run."))


# ================================================================================================= list
class ListArgs(Args):
    geometry_id: str | None = Field(None, description="Only studies of this geometry.")
    type: StudyType | None = Field(None, description="Only studies of this type.")
    limit: int = Field(LIST_DEFAULT, ge=1, le=LIST_MAX, description="Most rows to return.")
    offset: int = Field(0, ge=0, description="Rows to skip, to read on.")


class ListRow(StudyBrief):
    results: int = Field(description="Stored results that were made from this study.")


class ListOutput(BaseModel):
    studies: list[ListRow] = Field(description="The one changed last comes first.")
    total: int = Field(description="Studies that match, whether listed or not.")
    next_offset: int | None = Field(description="Pass it as 'offset' to read on; null when this is the end.")
    unreadable: list[str] = Field(description="Ids of studies whose record cannot be read; study.delete removes one.")


@command("study.list", summary="List the stored studies, the one changed last first: name, type, geometry and what each holds.",
         input=ListArgs, output=ListOutput, tags=("study",))
def list_studies(ctx: Context, args: ListArgs) -> ListOutput:
    """Start here to find a study_id. study.get shows one study in full."""
    ws = ctx.workspace
    rows, unreadable, named = [], [], False
    for folder in store.record_folders(ws):
        try:
            stored = store.open_study(ws, folder.name)
        except FeaError:
            unreadable.append(folder.name)
            continue
        spec = stored.spec
        named = named or spec.geometry_id == args.geometry_id
        if (args.geometry_id is None or spec.geometry_id == args.geometry_id) and (args.type is None or StudyType(spec.type) is args.type):
            rows.append(stored)
    if args.geometry_id is not None and not named:
        # no id, an id of another kind or a part that is not here: refused with the stored ones, where an empty list reads as 'this part has no study'
        geometry_folder(ws, args.geometry_id)
    page = rows[args.offset:args.offset + args.limit]
    end = args.offset + len(page)
    return ListOutput(studies=[ListRow(**_brief(s), results=len(store.runs_of(ws, s))) for s in page], total=len(rows),
                      next_offset=end if end < len(rows) else None, unreadable=unreadable)


# ================================================================================================== get
def _defaults() -> dict[str, Any]:
    """The JSON of every setting of a study that has a default."""
    out: dict[str, Any] = {}
    for name, info in StudySpec.model_fields.items():
        if info.is_required():
            continue
        value = info.get_default(call_default_factory=True)
        out[name] = value.model_dump(mode="json") if isinstance(value, BaseModel) else js(value)
    return out


def _no_nulls(value: Any) -> Any:
    """JSON without the keys that hold null: in the study contract an absent optional setting and null mean the same."""
    if isinstance(value, dict):
        return {k: _no_nulls(v) for k, v in value.items() if v is not None}
    if isinstance(value, list):
        return [_no_nulls(v) for v in value]
    return value


def compact(spec: StudySpec) -> dict[str, Any]:
    """A study as JSON without what is at its default; reading it back with the contract gives the same study."""
    full, defaults = spec.model_dump(mode="json"), _defaults()
    out: dict[str, Any] = {}
    for name, value in full.items():
        default = defaults.get(name, ...)
        if value == default:
            continue
        if isinstance(value, dict) and isinstance(default, dict):  # an option group: only the settings that were changed
            value = {k: v for k, v in value.items() if default.get(k, ...) != v}
        out[name] = _no_nulls(value)
    return out


class GetArgs(StudyArgs):
    revision: int | None = Field(None, ge=1, description="Show the study as it was at this revision. Default: as it is now.")
    part: Literal["materials", "supports", "loads", "thermal", "contacts", "amplitudes", "assumptions", "initial_velocity", "rigid_walls"] | None = Field(None, description=(
        "Return only this list, from 'offset' on. For a study too long for one answer: 'left_out' says which lists were cut."))
    offset: int = Field(0, ge=0, description="With 'part': items to skip.")


class RevisionRow(BaseModel):
    revision: int
    at: str
    change: str = Field(description="The command that made it: created, updated, copied.")
    note: str
    changes: int = Field(description="How many things it changed; study.diff puts them into words.")


class RunRow(BaseModel):
    result_id: str
    at: str
    revision: int | None = Field(description="The revision of the study that was run.")
    mesh_id: str | None
    status: str | None = Field(description="Status of the result's confidence card: pass, warn or fail; null without a card.")
    complete: bool = Field(description="False: the run stopped before its end (a limit load, for one) and the result holds only what it had reached.")


class GetOutput(StudyBrief):
    shown_revision: int = Field(description="The revision that 'study' shows.")
    study: dict[str, Any] = Field(description=(
        "The study in the JSON of the study contract, rules as written, values in SI units. Settings at their defaults are left out: "
        "study.check names the defaults that matter as assumptions."))
    complete: bool = Field(description="True: 'study' is the whole study and can be given to study.create as it is.")
    left_out: list[str] = Field(description="Lists that were cut to fit, and how to read the rest.")
    revisions: list[RevisionRow] = Field(description="The latest revisions, newest first.")
    results: list[RunRow] = Field(description="The latest stored results made from this study, newest first.")


@command("study.get", summary="Show one study as stored: every piece, its revisions and the results made from it.",
         input=GetArgs, output=GetOutput, tags=("study",))
def get(ctx: Context, args: GetArgs) -> GetOutput:
    """The exact content, for editing. For the meaning in plain language, with assumptions and checks, use study.check."""
    ws = ctx.workspace
    stored = store.open_study(ws, args.study_id)
    spec = store.spec_at(stored, args.revision)
    data, left_out, complete = compact(spec), [], True
    if args.part is not None:
        items = data.get(args.part) or []
        if args.offset and args.offset >= len(items):
            raise InputError(f"'{args.part}' of study '{stored.id}' has {counted(len(items), 'item')}, so nothing is at offset {args.offset}",
                             code="bad_offset", hint=f"offset 0 to {max(len(items) - 1, 0)}")
        shown = _fit(items[args.offset:], GET_CHARS)
        end = args.offset + len(shown)
        data, complete = {args.part: shown}, False
        left_out.append(f"only '{args.part}', items {args.offset} to {end - 1} of {len(items)}" + (f"; read on with offset={end}" if end < len(items) else "")
                        if items else f"'{args.part}' is empty")
    elif _chars(data) > GET_CHARS:
        long_lists = sorted((name for name in LISTS if len(data.get(name) or []) > 1), key=lambda n: -_chars(data[n]))
        for name in long_lists:
            room = max(GET_CHARS - (_chars(data) - _chars(data[name])), GET_CHARS // (2 * len(long_lists)))
            shown = _fit(data[name], room)
            if len(shown) < len(data[name]):
                left_out.append(f"'{name}': the first {len(shown)} of {len(data[name])} are shown; read on with part='{name}', offset={len(shown)}")
                data[name], complete = shown, False
            if _chars(data) <= GET_CHARS:
                break
    history = stored.history[::-1][:REVISIONS_LISTED]
    return GetOutput(
        **_brief(stored), shown_revision=args.revision or stored.revision, study=data, complete=complete, left_out=left_out,
        revisions=[RevisionRow(revision=int(h["revision"]), at=str(h.get("at") or ""), change=str(h.get("change") or ""), note=str(h.get("note") or ""),
                               changes=int(h.get("n_changes") or 0)) for h in history],
        results=[RunRow(result_id=str(r["result_id"]), at=str(r.get("at") or ""), revision=r.get("revision"), mesh_id=r.get("mesh_id"), status=r.get("status"),
                        complete=bool(r.get("complete", True)))
                 for r in store.runs_of(ws, stored)[:RESULTS_LISTED]])


# =============================================================================================== update
class Pieces(Args):
    """Typed pieces of a study, as the study contract defines them. Quantities are numbers in SI units or text with units such as '5 kN'."""

    materials: list[MaterialAssignment] | None = Field(None, description=(
        "Which material each body has: {'material': 'steel'} for all bodies, {'bodies': {'by': 'id', 'ids': [2]}, 'material': 'copper'} for some, "
        "or full properties in place of a library name (materials.check tests them)."))
    supports: list[Support] | None = Field(None, description=(
        "How the part is held: {'kind': 'fixed', 'faces': rule}; {'kind': 'displacement', 'faces': rule, 'ux': '0.1 mm'}; "
        "{'kind': 'frictionless', 'faces': rule}. " + RULE_DOC))
    loads: list[Load] | None = Field(None, description=(
        "{'kind': 'force', 'faces': rule, 'vector': [0, 0, '-5 kN']} (the total on the faces); {'kind': 'pressure', 'faces': rule, 'magnitude': '2 MPa'}; "
        "{'kind': 'gravity'}; {'kind': 'temperature_change', 'delta': '50 K'}."))
    thermal: list[ThermalCondition] | None = Field(None, description=(
        "{'kind': 'fixed_temperature', 'faces': rule, 'temperature': '20 degC'}; {'kind': 'heat_flow', 'faces': rule, 'power': '15 W'}; "
        "{'kind': 'heat_flux', 'faces': rule, 'flux': '500 W/m^2'}; {'kind': 'convection', 'faces': rule, 'coefficient': '25 W/(m^2*K)', "
        "'ambient_temperature': '20 degC'}; {'kind': 'radiation', ...}; {'kind': 'internal_heat', 'power': '3 W'}."))
    contacts: list[Contact] | None = Field(None, description="{'kind': 'bonded' | 'frictionless' | 'frictional', 'faces_a': rule, 'faces_b': rule, 'friction': 0.2}.")
    amplitudes: list[Amplitude] | None = Field(None, description="Histories that scale a load in time: {'name': 'ramp', 'points': [[0, 0], ['5 ms', 1]]}.")
    assumptions: list[str] | None = Field(None, description="What the owner states as true for this study, in the owner's words; shown with every result.")
    initial_velocity: list[InitialVelocity] | None = Field(None, description=(
        "Start velocity of whole bodies in a dynamic or quasi_static study, for a drop or an impact: {'velocity': [0, 0, '-4 m/s']} for every body, with 'bodies': rule for some."))
    rigid_walls: list[RigidWall] | None = Field(None, description=(
        "Fixed or moving planes that explicit events can hit: {'point': [0, 0, '-1 mm'], 'normal': [0, 0, 1]}; the normal points to the side the part is on."))
    general_contact: GeneralContact | None = Field(None, description=(
        "Explicit events: every outer face can touch every other one: {'friction': 0.2}, with 'bodies': rule for some bodies. A study has one; given again it takes the place of the first."))


class UpdateArgs(StudyArgs):
    expect_revision: int | None = Field(None, ge=1, description="Refuse the change when the study is no longer at this revision (somebody else changed it).")
    name: str | None = Field(None, min_length=1, max_length=200)
    type: StudyType | None = Field(None, description="Change what is solved; the pieces stay, and study.check says which of them the new type ignores.")
    geometry_id: str | None = Field(None, description="Move the study to another imported part. Rules are kept as written and are settled on the new part.")
    add: Pieces | None = Field(None, description="Pieces to append to what the study holds: {'loads': [...], 'supports': [...]}.")
    replace: Pieces | None = Field(None, description="Whole lists to put in place of the ones the study holds, in the same form; a list that is not named stays.")
    remove: list[str] = Field(default_factory=list, max_length=200, description=(
        "What to take out, by its place before this change: 'loads[1]', 'supports[0]', 'assumptions[2]'; a whole list ('contacts'); an optional part "
        "('environment', 'transient', 'temperature_from', 'general_contact', 'geometry_id'); or an option group to return it to its defaults ('solver', 'mesh'). One option "
        "of solver.extra: solver={'extra': {'name': null}}."))
    solver: SolverOptions | None = Field(None, description=(
        "Only the settings given change: backend auto, inhouse or ccx; device auto, cpu or gpu; precision mixed, emulated or double; "
        "integration; linear_solver; tolerance; threads; extra, whose keys are added one by one, and null takes one out."))
    modal: ModalOptions | None = Field(None, description="Only the settings given change: n_modes, min_frequency, max_frequency.")
    buckling: BucklingOptions | None = Field(None, description="Only the settings given change: n_modes, accuracy.")
    nonlinear: NonlinearOptions | None = Field(None, description="Only the settings given change: large_deformation, plasticity and the load increments.")
    transient: TransientOptions | None = Field(None, description="Time options of a quasi_static or dynamic study; 'duration' is needed each time.")
    thermal_options: ThermalOptions | None = Field(None, description="Only the settings given change: transient, initial_temperature.")
    environment: CoolingEnvironment | None = Field(None, description=(
        "Surroundings of an electronics_cooling study; only the settings given change: air_temperature, pressure, gravity, velocity, "
        "surroundings_temperature, emissivity, fluid, faces."))
    mesh: MeshRecipe | None = Field(None, description=(
        "The mesh settings written in the study; only the settings given change. A run takes a stored mesh as it is and never makes one, so they only say which mesh was "
        "meant: mesh.generate makes a mesh, and remove=['mesh'] takes them out."))
    reference_temperature: Temperature | None = Field(None, description="Temperature at which the part is free of thermal stress.")
    temperature_from: str | None = Field(None, description="thermal_stress only: id of a stored thermal result to take the temperatures from.")
    note: str = Field("", max_length=500, description="Why, in a few words; kept with the revision.")

    @model_validator(mode="before")
    @classmethod
    def _pieces_have_a_place(cls, data: Any) -> Any:
        """A piece such as 'loads' given as an argument of its own: say where it goes."""
        astray = [name for name in Pieces.model_fields if name in data] if isinstance(data, dict) else []
        if astray:
            verb, them = ("is no argument", "it") if len(astray) == 1 else ("are no arguments", "them")
            raise ValueError(f"{listed([repr(n) for n in astray])} {verb} of study.update: give {them} under 'add' (to append) or "
                             f"'replace' (to put in place of what the study holds), for example add={{'{astray[0]}': ...}}")
        return data


class UpdateOutput(StudyBrief):
    changed: bool = Field(description="False: the study already was as asked, and no revision was added.")
    changes: list[str] = Field(description="What changed, in words.")
    more_changes: int = Field(description="Changes not listed here; study.diff has them.")
    rule_problems: list[str] = Field(description=RULE_PROBLEMS_DOC)
    warnings: list[str] = Field(description=WARNINGS_DOC)
    next: str


def _remove(data: dict[str, Any], paths: Sequence[str]) -> None:
    """Take the named parts out of the JSON of a study. Indexes are places before the change."""
    indexed: dict[str, set[int]] = {}
    for path in paths:
        match = _PATH.fullmatch(path.strip())
        name, index = (match[1], match[2]) if match else (None, None)
        if name not in REMOVABLE or (index is not None and name not in LISTS):
            raise InputError(f"'{path}' is not something study.update can remove", code="bad_path",
                             hint=f"an item such as 'loads[1]' (lists: {', '.join(LISTS)}), or one of: {', '.join(REMOVABLE)}")
        if index is None:
            data.pop(name, None)
            if name in LISTS:
                data[name] = []
            continue
        have = len(data.get(name) or [])
        if int(index) >= have:
            raise InputError(f"'{path}' cannot be removed: '{name}' has {counted(have, 'item')}", code="bad_path",
                             hint=f"items are counted from 0, so the last one is '{name}[{have - 1}]'" if have else f"'{name}' is empty; study.get shows the study")
        indexed.setdefault(name, set()).add(int(index))
    for name, gone in indexed.items():
        if isinstance(data.get(name), list):
            data[name] = [item for i, item in enumerate(data[name]) if i not in gone]


def _merge_extra(old: dict[str, Any], given: dict[str, Any]) -> dict[str, Any]:
    """The options of ``solver.extra`` after an update: a key that is given is set, null takes it out, the others stay."""
    gone = [key for key, value in given.items() if value is None]
    missing = [key for key in gone if key not in old]
    if missing:
        raise InputError(f"solver.extra has no option {listed([repr(k) for k in missing])} to take out", code="bad_path",
                         hint=f"it holds {listed(sorted(old), 20)}" if old else "it is empty; study.get shows the study")
    return {**{k: v for k, v in old.items() if k not in gone}, **{k: v for k, v in given.items() if v is not None}}


def _changed(spec: StudySpec, args: UpdateArgs) -> StudySpec:
    """The study after one study.update: remove, then replace and set, then add; the whole is validated again."""
    data = spec.model_dump(mode="json")
    _remove(data, args.remove)
    for name in LISTS:
        value = getattr(args.replace, name) if args.replace is not None else None
        if value is not None:
            data[name] = [v.model_dump(mode="json") if isinstance(v, BaseModel) else v for v in value]
    for name in GROUPS:
        new = getattr(args, name)
        if new is not None:
            given = {k: v for k, v in new.model_dump(mode="json").items() if k in new.model_fields_set}
            if name == "solver" and "extra" in given:
                given["extra"] = _merge_extra((data.get(name) or {}).get("extra") or {}, given["extra"])
            data[name] = {**(data.get(name) or {}), **given}
    for name in ("name", "geometry_id", "reference_temperature", "temperature_from"):
        if getattr(args, name) is not None:
            data[name] = getattr(args, name)
    if args.type is not None:
        data["type"] = args.type.value
    if args.add is not None:
        for name in LISTS:
            more = getattr(args.add, name)
            if more:
                data[name] = [*(data.get(name) or []), *(v.model_dump(mode="json") if isinstance(v, BaseModel) else v for v in more)]
    for pieces in (args.replace, args.add):
        if pieces is not None and pieces.general_contact is not None:
            data["general_contact"] = pieces.general_contact.model_dump(mode="json")
    return store.parse_study(data, "study.update")


def _changes_shown(changes: Sequence[str]) -> tuple[list[str], int]:
    shown = _fit_texts([clip(c, 600) for c in changes[:CHANGES_LISTED]], CHANGES_CHARS)
    return shown, len(changes) - len(shown)


@command("study.update", summary="Change a study in typed pieces: materials, supports, loads, heat, contacts, start velocities, walls and options.",
         input=UpdateArgs, output=UpdateOutput, read_only=False, destructive=False, tags=("study",))
def update(ctx: Context, args: UpdateArgs) -> UpdateOutput:
    """One call may remove, replace and add, in that order: 'remove', then 'replace' and the settings given, then 'add'. The whole
    study is validated again and kept as a new revision; the earlier ones stay (study.diff compares them, study.copy brings one back).
    Of an option group, and of solver.extra key by key, only what is given changes.
    Quantities take numbers in SI units or text with units such as '5 kN', '2 MPa', '20 degC', '0.1 mm'."""
    ws = ctx.workspace

    def written(had: Sequence[str]) -> list[str]:
        """The mesh settings the caller has written into the study, after this change."""
        given = args.mesh.model_dump(include=args.mesh.model_fields_set) if args.mesh is not None else {}
        kept = [] if "mesh" in [path.strip() for path in args.remove] else [name for name in had if name not in given]
        return [*kept, *(name for name, value in given.items() if value is not None)]

    def make(spec: StudySpec) -> StudySpec:
        new = _changed(spec, args)
        store.check_material_names(new)
        if new.geometry_id != spec.geometry_id:
            _check_geometry(ws, new.geometry_id)
        return new

    stored, changes = store.new_revision(ws, args.study_id, make, change="updated", note=args.note, expect_revision=args.expect_revision,
                                          mesh_written=written)
    shown, more = _changes_shown(changes)
    problems = _rule_problems(ws, stored.spec)
    return UpdateOutput(**_brief(stored), changed=bool(changes), changes=shown, more_changes=more, rule_problems=problems, warnings=_warnings_now(ws, stored.spec, stored.record.get("mesh_written")),
                        next=_next(problems, "setup.render shows the study on the part; study.check says whether it can run."))


# ================================================================================================= copy
class CopyArgs(StudyArgs):
    name: str | None = Field(None, min_length=1, max_length=200, description="Name of the copy. Default: the name with ' (copy)'.")
    revision: int | None = Field(None, ge=1, description="Copy the study as it was at this revision. Default: as it is now.")
    note: str = Field("", max_length=500, description="Why, in a few words; kept with the copy.")


class CopyOutput(StudyBrief):
    copied_from: str
    copied_revision: int


@command("study.copy", summary="Copy a study, or one of its earlier revisions, into a new study to try a variant.",
         input=CopyArgs, output=CopyOutput, read_only=False, destructive=False, tags=("study",))
def copy(ctx: Context, args: CopyArgs) -> CopyOutput:
    """The copy starts at revision 1 and shares nothing with the original. Use it for a what-if, or to bring an earlier
    revision back without losing the later ones."""
    ws = ctx.workspace
    source = store.open_study(ws, args.study_id)
    revision = args.revision or source.revision
    spec = store.spec_at(source, revision)
    new = spec.model_copy(update={"name": args.name or f"{spec.name} (copy)"})
    made = store.new_study(ws, new, change="copied", note=args.note or f"copy of {source.id} at revision {revision}", mesh_written=store.mesh_written_at(source, revision))
    return CopyOutput(**_brief(made), copied_from=source.id, copied_revision=revision)


# =============================================================================================== delete
class DeleteOutput(BaseModel):
    study_id: str
    deleted: bool
    revisions: int = Field(description="Revisions that went with it.")
    results_kept: list[str] = Field(description="Stored results made from this study. They stay: each holds the study it was run with.")


@command("study.delete", summary="Permanently delete one study with all its revisions; results made from it are kept.",
         input=StudyArgs, output=DeleteOutput, read_only=False, destructive=True, tags=("study",))
def delete(ctx: Context, args: StudyArgs) -> DeleteOutput:
    """There is no undo. A stored result keeps its own copy of the study it was run with, so results are not affected.
    A study that a queued or running job still needs is not deleted."""
    ws = ctx.workspace
    store.remember(ws)
    folder = store.find_folder(ws, args.study_id)
    store.refuse_while_in_use(ws, study_id=args.study_id)  # a run would end as a result without its study, or fail half-way
    try:
        stored = store.open_study(ws, args.study_id)
        revisions, kept = stored.revision, [str(r["result_id"]) for r in store.runs_of(ws, stored)]
    except FeaError:  # a damaged record can still be removed
        stored, revisions, kept = store.StoredStudy(folder, {}, StudySpec(name="damaged", type=StudyType.STATIC, materials=[])), 0, []
    store.remove_study(stored)
    return DeleteOutput(study_id=args.study_id, deleted=True, revisions=revisions, results_kept=kept)


# ================================================================================================= diff
class DiffArgs(StudyArgs):
    revision: int | None = Field(None, ge=1, description=(
        "The earlier state. Default: the revision before the latest one, so that the answer is what the last change did. "
        "With 'with_study_id': the revision of this study to compare, default the latest."))
    with_revision: int | None = Field(None, ge=1, description="The later state. Default: the latest revision (of 'with_study_id' when that is given).")
    with_study_id: str | None = Field(None, description="Compare with another study instead of with another revision of this one.")


class DiffOutput(BaseModel):
    before: str = Field(description="What was compared: the earlier state.")
    after: str = Field(description="The later state.")
    same: bool
    changes: list[str] = Field(description="Every difference, in words, from 'before' to 'after'.")
    more_changes: int = Field(description="Differences not listed because the answer would be too long.")


@command("study.diff", summary="Say in words what differs between two revisions of a study, or between two studies.",
         input=DiffArgs, output=DiffOutput, tags=("study",))
def diff(ctx: Context, args: DiffArgs) -> DiffOutput:
    """With only a study_id: what the last change did. Use it before a run to confirm that a variant differs from the
    original only where it is meant to."""
    ws = ctx.workspace
    first = store.open_study(ws, args.study_id)
    if args.with_study_id is None:
        a_rev = args.revision or max(first.revision - 1, 1)
        b_rev = args.with_revision or first.revision
        second = first
    else:
        second = store.open_study(ws, args.with_study_id)
        a_rev, b_rev = args.revision or first.revision, args.with_revision or second.revision
    a, b = store.spec_at(first, a_rev), store.spec_at(second, b_rev)
    changes = store.changes_in_words(a, b)
    if not changes and a != b:
        changes = ["A setting that the comparison does not put into words differs; study.get shows both."]
    shown, more = _changes_shown(changes)
    return DiffOutput(before=f"{first.id} revision {a_rev} ('{a.name}')", after=f"{second.id} revision {b_rev} ('{b.name}')", same=not changes,
                      changes=shown, more_changes=more)


# ================================================================================================ check
class Blocker(BaseModel):
    code: str = Field(description="Stable name of what blocks the run; for a failing check, the name of the check.")
    text: str
    fix: str = Field(description="What to do about it.")
    where: str | None = Field(description="The part of the study it is about, e.g. 'loads[0]'.")
    can_override: bool = Field(description=(
        "True: a failing check that study.run passes when the owner has read it and decided so: override_checks=['<code>']. Never decide it yourself."))


class Ask(BaseModel):
    code: str
    text: str = Field(description="What the owner has to read and decide.")
    accept_with: str = Field(description="The argument of study.run that carries the owner's yes.")


class Finding(BaseModel):
    name: str
    status: str = Field(description="warn: read it before the run. info: for the record.")
    message: str
    hint: str
    where: str | None
    faces: list[int]


class AssumptionRow(BaseModel):
    text: str
    source: str = Field(description="owner: stated by the owner. default: a default nobody chose. engine: decided by the software.")
    topic: str


class SolverRow(BaseModel):
    backend: str = Field(description="inhouse or ccx (CalculiX).")
    status: str = Field(description="yes: it can run this study. no or pending: it cannot, see 'reason'.")
    reason: str
    device: str | None = Field(description="gpu or cpu; null when no mesh is chosen yet, or when only the run can tell (device_reason says why).")
    device_reason: str
    passed_over: list[str] = Field(description="Backends that an automatic choice tried first, and why each was left.")


class CheckArgs(StudyArgs):
    mesh_id: str | None = Field(None, description="The mesh the run would use (mesh.list). May be left out when the study's geometry has exactly one mesh.")
    detail: Literal["summary", "checks", "assumptions", "description"] = Field("summary", description=(
        "summary: everything, long lists cut. The others return one list in full, from 'offset' on: every check that is not a pass, "
        "every assumption, or every sentence of the description."))
    offset: int = Field(0, ge=0, description="With a 'detail' other than summary: rows to skip.")


class CheckOutput(BaseModel):
    can_run: Literal["yes", "ask_owner", "no"] = Field(description=(
        "yes: study.run would start. ask_owner: only with the owner's yes to every point in 'ask_owner'. no: see 'blocked_by'."))
    verdict: str = Field(description="The decision in one or two sentences.")
    study_id: str
    revision: int
    name: str
    type: str
    geometry_id: str | None
    mesh_id: str | None = Field(description="The mesh this check looked at.")
    mesh: str | None = Field(description="That mesh in a few words.")
    blocked_by: list[Blocker] = Field(description="What stops a run. Empty when nothing does.")
    ask_owner: list[Ask] = Field(description="What a run needs the owner's yes for. Show each to the owner in full; never accept on your own judgement.")
    solver: SolverRow | None = Field(description="The solver a run would use, and where it would compute.")
    description: list[str] = Field(description="The study in plain language, as the owner should confirm it.")
    check_counts: dict[str, int] = Field(description="Checks by outcome: pass, info, warn, fail.")
    findings: list[Finding] = Field(description="Checks that warn, then those that inform. Failing ones are in 'blocked_by'.")
    assumption_counts: dict[str, int] = Field(description="Assumptions by who decided them: owner, default, engine.")
    assumptions: list[AssumptionRow] = Field(description="What a result of this study would rest on: the owner's statements first.")
    not_checked_yet: list[str] = Field(description="What only the run itself checks, on the mesh.")
    notes: list[str] = Field(description="Lists that were cut, and how to read the rest.")


@dataclass
class Assessment:
    """Everything study.check and setup.render learn about a study from the stored records."""

    stored: store.StoredStudy
    geometry: Any = None  # StoredGeometry
    mesh: Any = None  # StoredMesh
    found: store.Resolution | None = None
    blocked: list[Blocker] = field(default_factory=list)
    asks: list[store.Point] = field(default_factory=list)
    checks: list[Any] = field(default_factory=list)  # PreflightCheck
    assumptions: list[Any] = field(default_factory=list)  # Assumption
    sentences: list[str] = field(default_factory=list)
    solver: SolverRow | None = None
    solver_words: str = ""  # why the runner cannot take the study, as it said it
    solver_code: str | None = None  # and the code of that refusal
    not_checked: list[str] = field(default_factory=list)

    @property
    def study(self) -> StudySpec:
        """The study with every rule settled that the stored records can settle."""
        return self.found.study if self.found is not None else self.stored.spec


#: Preflight findings that this command reports in its own words (it knows the records they are about).
_OWN_WORDS = ("unresolved_selector", "model_not_given")
#: Codes with which a solver refuses one input of a study. The pre-run check of the backend ('backend_support') is made from the same
#: refusal and names the input, so the two are one cause.
INPUT_REFUSED = ("input_not_supported", "ccx_input_not_supported")
#: Preflight findings about a rule that picks nothing. Where this module settled the rule itself, it has said so already
#: ('selection_error', 'rule_problems'), with the faces that do exist.
_SELECTION_CHECKS = ("empty_selection", "unknown_face", "unknown_body", "face_name_changed", "face_name_rule")
MESH_CHECKS_AT_RUN = ("The checks that need the mesh itself run at the start of study.run and block it like the ones here: mesh density on loaded and "
                      "supported faces, elements through thin walls, sharp corners under load, and whether every face of the study has mesh triangles.")


def _block(code: str, text: str, fix: str = "", where: str | None = None, *, can_override: bool = False) -> Blocker:
    return Blocker(code=code, text=clip(text, store.POINT_CHARS), fix=clip(fix, 400), where=where, can_override=can_override)


def _point_blockers(points: Sequence[store.Point]) -> list[Blocker]:
    return [_block(p.code, p.text, p.fix) for p in points if p.accept_with is None]


def _words(exc: BaseException) -> str:
    """What an error says, as the end of a sentence."""
    return clip((getattr(exc, "message", None) or str(exc) or type(exc).__name__).rstrip(". "), 300)


#: Pieces of a study that are left out one at a time to find the one a check cannot read (``_piece_behind``).
_PIECES = ("environment", "loads", "thermal", "supports", "contacts", "amplitudes", "transient", "rigid_walls", "initial_velocity", "general_contact",
           "thermal_options", "nonlinear", "modal", "buckling", "solver", "mesh", "reference_temperature", "temperature_from")


def _piece_behind(study: StudySpec, check: Callable[[StudySpec], Any]) -> str | None:
    """The piece of a study that makes ``check`` raise: the first without which it does not. Of a list, the one entry behind it."""
    def passes(changed: dict[str, Any]) -> bool:
        try:
            check(study.model_copy(update=changed))
        except Exception:  # noqa: BLE001 - whatever it raises: this piece is not the cause
            return False
        return True

    for name in _PIECES:
        value, default = getattr(study, name), type(study).model_fields[name].get_default(call_default_factory=True)
        if value == default or not passes({name: default}):
            continue
        if isinstance(value, list):
            return next((f"{name}[{i}]" for i in range(len(value)) if passes({name: value[:i] + value[i + 1:]})), name)
        return name
    return None


def _checks_of(study: StudySpec, **given: Any) -> list[Any]:
    """``check_study``. An error inside one of its checks is raised as one that names the piece of the study the check cannot read."""
    from fea.studies.preflight import check_study

    try:
        return check_study(study, **given)
    except Exception as exc:  # noqa: BLE001 - a value stored earlier that a check cannot take: said with its place, never as a fault of the command
        where = _piece_behind(study, lambda changed: check_study(changed, **given))
        piece = f"'{where}'" if where else "a value of the study"
        log.warning("the checks before a run failed on study '%s' (%s): %s", study.name, where, exc, exc_info=not isinstance(exc, FeaError))
        raise InputError(f"the checks before a run cannot read {piece}: {_words(exc)}", code="check_failed",
                         hint=f"correct {piece} with study.update; study.get shows it as stored", details={"where": where}) from exc


def _mesh_for_checks(study: StudySpec, mesh_record: Any) -> dict[str, Any]:
    """What the checks get of the chosen mesh: its node count from the record, as a rule. For a study with a contact the mesh
    itself, with the quality report stored beside it: only the nodes tell whether the two sides of a contact are joined."""
    if mesh_record is None:
        return {}
    if not study.contacts:
        return {"mesh_nodes": store.mesh_size(mesh_record)[0]}
    from fea.core.mesh import Mesh

    return {"mesh": Mesh.load(mesh_record.folder / "mesh.h5"), "mesh_checks": mesh_record.meta.get("quality")}


def _source_problem(ws: Any, result_id: str, mesh_record: Any, elements: bool) -> tuple[str, str, str] | None:
    """What speaks against taking nodal temperatures from a stored result, read from its record alone: a code, the reason as the
    end of a sentence about the result, and what to do. None when nothing does. ``elements``: the element count must fit the
    mesh as well, as the runner asks of a load."""
    from fea.results import store as results

    try:
        info = results.result_info(ws, result_id)
    except NotFoundError:
        return "unknown_result", "is not in this workspace", "results.list shows the stored results"
    except InputError as exc:  # no result has such an id (a space, a capital, a path), or its file is of a newer version
        return exc.code, f"cannot be read: {_words(exc)}", exc.hint or "results.list shows the stored results"
    kind = (info.get("study") or {}).get("type", "unknown")
    fields = (info.get("fields") or {}).get("node_fields")
    if fields is not None and "temperature" not in fields:
        return "no_temperature", f"holds no temperatures: it is the result of a {kind} study", "name the result of a thermal study; results.list shows the stored results"
    if mesh_record is not None:
        there, here = (int(info["mesh"]["n_nodes"]), int(info["mesh"]["n_tets"])), store.mesh_size(mesh_record)
        if there[0] != here[0] or (elements and there[1] != here[1]):
            return ("temperature_mesh_mismatch", f"was made on another mesh ({there[0]:,} nodes, {there[1]:,} elements) than '{mesh_record.id}' "
                    f"({here[0]:,} nodes, {here[1]:,} elements), so its temperatures do not fit", f"run the thermal study on mesh '{mesh_record.id}' and name that result")
    return None


def _temperature_blockers(ws: Any, study: StudySpec, mesh_record: Any = None) -> list[Blocker]:
    """A blocker for every stored result that the study takes temperatures from and cannot: missing, without temperatures, of another mesh."""
    named: list[tuple[str, str, str, bool, str]] = []
    if StudyType(study.type) is StudyType.THERMAL_STRESS and study.temperature_from:
        named.append(("temperature_from", "The study", study.temperature_from, False, "remove 'temperature_from' so the temperatures are solved first"))
    named += [(f"loads[{i}].result_id", f"loads[{i}]", load.result_id, True, "give the temperature as a load of kind 'temperature_change' or 'temperature_linear'")
              for i, load in enumerate(study.loads) if load.kind == "temperature_result"]
    out: list[Blocker] = []
    for where, who, result_id, elements, instead in named:
        try:
            problem = _source_problem(ws, result_id, mesh_record, elements)
        except Exception as exc:  # noqa: BLE001 - a record that cannot be read is an answer about this field, not a fault of the command
            log.warning("the temperature source %r of study '%s' could not be read: %s", result_id, study.name, exc, exc_info=True)
            problem = ("check_failed", f"cannot be read: {_words(exc)}", "results.list shows the stored results")
        if problem is not None:
            code, reason, fix = problem
            out.append(_block(code, f"{who} takes its temperatures from result '{result_id}', which {reason}.", f"{fix}; or {instead}", where))
    return out


def assess(ws: Any, study_id: str, mesh_id: str | None) -> Assessment:
    """Read a study against its geometry and its mesh without loading either: rules, checks, assumptions, solver."""
    from fea.studies.assumptions import collect_assumptions
    from fea.studies.describe import describe_study

    out = Assessment(stored=store.open_study(ws, study_id))
    spec = out.stored.spec
    model = None
    said_already: set[str] = set()

    def tried(what: str, call: Callable[[], Any], default: Any = None) -> Any:
        """One part of the assessment. An error inside it becomes a blocker that names the piece of the study behind it where
        that is known, so that the other parts are still made and a verdict always comes back."""
        try:
            return call()
        except Exception as exc:  # noqa: BLE001 - see above
            failed = isinstance(exc, FeaError) and exc.code == "check_failed"
            if not failed:
                log.warning("study.check: %s failed for study %s: %s", what, study_id, exc, exc_info=not isinstance(exc, FeaError))
            words = _words(exc.__cause__ if failed and exc.__cause__ is not None else exc)
            if words not in said_already:  # one cause stops several parts: it is said once
                said_already.add(words)
                text = f"{exc.message[:1].upper()}{exc.message[1:]}." if failed else f"{what[:1].upper()}{what[1:]} could not be read: {words}."
                out.blocked.append(_block("check_failed", text, getattr(exc, "hint", None) or "study.get shows the study as stored; correct the value with study.update",
                                          exc.details.get("where") if failed else None))
            return default

    if not spec.geometry_id:
        out.blocked.append(_block("study_without_geometry", f"The study '{spec.name}' names no geometry, so there is nothing to solve on.",
                                  "study.update with geometry_id=... (geometry.list shows the imported parts)", "geometry_id"))
    else:
        try:
            out.geometry = store.open_geometry(ws, spec.geometry_id)
            model = out.geometry.model
        except NotFoundError as exc:
            out.blocked.append(_block("unknown_geometry", f"The geometry '{spec.geometry_id}' of the study is not in this workspace.", exc.hint or "", "geometry_id"))
        except FeaError as exc:  # an id stored earlier that no geometry can have, or a record that cannot be read
            out.blocked.append(_block(exc.code, f"The geometry '{spec.geometry_id}' of the study cannot be opened: {_words(exc)}.", exc.hint or "", "geometry_id"))
    if model is not None:
        points = store.geometry_points(out.geometry)
        try:
            out.mesh = store.choose_mesh(ws, spec.geometry_id, mesh_id)
        except InputError as exc:
            if mesh_id is not None or exc.code not in ("no_mesh", "mesh_not_chosen"):
                raise
            out.blocked.append(_block(exc.code, exc.message[:1].upper() + exc.message[1:] + ".", exc.hint or ""))
        out.found = tried("the rules of the study", lambda: _settle(spec if out.mesh is None else _with_mesh_recipe(spec, out.mesh), model, load_cad=False))
        if out.found is not None:
            for p in out.found.problems:
                out.blocked.append(_block(p.code, f"{p.path}: {p.message}", p.hint or "geometry.faces lists the faces; geometry.highlight shows what a rule picks", p.path))
            if out.found.waiting:
                out.not_checked.append(f"The rule at {listed(out.found.waiting, 8)} can only be settled on the CAD shape; study.run does that, and refuses the run "
                                       "when it picks nothing. geometry.highlight shows now what it picks.")
        if out.mesh is not None:
            points += tried("the record of the mesh", lambda: store.mesh_points(ws, out.mesh, spec.geometry_id, out.found.study if out.found is not None and out.found.complete else None), [])
        out.blocked += _point_blockers(points)
        out.asks = [p for p in points if p.accept_with is not None]
    study = out.study
    out.blocked += _temperature_blockers(ws, study, out.mesh)

    said = {p.path for p in out.found.problems} if out.found is not None else set()
    of_mesh = tried("the mesh", lambda: _mesh_for_checks(study, out.mesh), {})
    out.checks = [c for c in tried("the checks before a run", lambda: _checks_of(study, geometry=model, **of_mesh), [])
                  if c.name not in _OWN_WORDS and not (c.name in _SELECTION_CHECKS and c.subject in said)]
    if out.geometry is not None:
        out.checks += [c for c in (tried("the mesh settings", lambda: _mesh_settings_finding(ws, spec, model, out.mesh, out.stored.record.get("mesh_written"))),) if c is not None]
    if out.mesh is not None:
        out.checks += [c for c in (tried("the size of the mesh", lambda: _size_finding(ws, out.mesh)),) if c is not None]
    for c in out.checks:
        if c.status == "fail":
            out.blocked.append(_block(c.name, c.message, c.hint, c.subject, can_override=_can_override(c)))
    out.solver = row = tried("the choice of the solver", lambda: _solver_row(out))  # first: what a study rests on depends on what solves it, and on the mesh
    backend, device = (row.backend, row.device) if row is not None else (None, None)
    mesh_meta = out.mesh.meta if out.mesh is not None else None
    out.assumptions = tried("the assumptions", lambda: list(collect_assumptions(_as_recorded(study, out.mesh), geometry=model, engine=backend, mesh_meta=mesh_meta)), [])
    out.sentences = tried("the description", lambda: [str(s) for s in describe_study(study, geometry=model, backend=backend, device=device)["sentences"]], [])
    for text, source in reversed(store.part_statements(out.geometry) if out.geometry is not None else []):  # with the sentence about the geometry, and among what the result rests on
        from fea.core.results import Assumption

        at = next((i + 1 for i, s in enumerate(out.sentences) if s.startswith("Geometry:")), len(out.sentences))
        out.sentences.insert(at, text)
        out.assumptions.insert(0, Assumption(text=text, source=source, topic="geometry"))
    out.assumptions = list({a.text: a for a in reversed(out.assumptions)}.values())[::-1]  # no row twice: the records of the part and of its mesh share some
    if out.mesh is not None:
        out.sentences.append(f"Mesh used: {store.mesh_line(ws, out.mesh)}.")
        if "mesh" not in of_mesh:  # with a contact in the study the mesh itself was read, and its checks are among the ones here
            out.not_checked.append(MESH_CHECKS_AT_RUN)
    else:  # the study's own mesh settings describe no mesh that exists
        out.sentences = [s for s in out.sentences if not s.startswith("Mesh:")] + ["Mesh: none chosen yet."]
    # One cause is listed once. A failing check says the solver's cause, with the setting to change, when it carries the solver's own
    # words, when it is about the choice of the backend, or when the solver refuses an input and the check of the backend names that
    # input (it is made from the same refusal). Whatever else the solver refuses is listed beside the other failures, or it would
    # stay hidden until they are corrected.
    failing = [c for c in out.checks if c.status == "fail"]
    named = bool(out.solver_words) and (any(out.solver_words in c.message or c.subject == "solver.backend" for c in failing)
                                        or (out.solver_code in INPUT_REFUSED and any(c.name == "backend_support" for c in failing)))
    if out.solver is not None and out.solver.status != "yes" and not named:
        out.blocked.append(_block("solver_cannot_run", f"The {out.solver.backend} solver cannot run this study: {out.solver.reason}.",
                                  "choose another backend with study.update solver={'backend': ...}, or change what the reason names", "solver"))
    return out


def _can_override(check: Any) -> bool:
    """Whether a run past this failing check can work: not without one material for every body, and not when the solver makes the same check."""
    return check.name not in store.NOT_OVERRIDABLE and not getattr(check, "final", False)


def _solver_row(found: Assessment) -> SolverRow | None:
    study = found.study
    try:
        choice = store.solver_choice(study)
    except Exception as exc:  # noqa: BLE001 - the table of another module: a fault there must not hide the rest of the check
        log.warning("the solver choice could not be read: %s", exc)
        return None
    device, why = None, "depends on the size of the mesh; no mesh is chosen yet"
    if found.mesh is not None:
        def free() -> int:  # asked only where the count decides: it reads the arrays of the mesh
            if found.found is None or not found.found.complete:
                raise InputError("a rule of the study is settled only at the run", code="rule_not_settled")
            return store.free_unknowns(found.mesh, study)

        on_gpu, why = store.gpu_plan(study, *store.mesh_size(found.mesh), choice.backend, free)
        device = None if on_gpu is None else "gpu" if on_gpu else "cpu"
    found.solver_words, found.solver_code = (choice.reason, choice.code) if choice.status != "yes" else ("", None)
    reason = choice.reason or ("it supports this study type" if choice.status == "yes" else "")
    if choice.hint and choice.status != "yes":
        reason += f" ({choice.hint})"
    return SolverRow(backend=choice.backend, status=choice.status, reason=reason, device=device, device_reason=why, passed_over=list(choice.passed_over))


def _verdict(found: Assessment) -> tuple[str, str]:
    name = found.stored.spec.name
    if found.blocked:
        first, others = found.blocked[0], len(found.blocked) - 1
        more = f" blocked_by has {counted(others, 'more point')}." if others else ""
        return "no", f"NO: the study '{name}' cannot run yet. {clip(first.text.rstrip('.'), 420)}.{more}"
    solver = found.solver
    how = f" on mesh {found.mesh.id}" if found.mesh is not None else ""
    how += f" with the {solver.backend} solver on the {solver.device.upper() if solver.device else 'CPU or GPU'}" if solver is not None else ""
    if found.asks:
        return "ask_owner", (f"ASK THE OWNER: the study '{name}' can run{how} only with the owner's yes to "
                             f"{counted(len(found.asks), 'point')} in ask_owner. Show each in full; do not accept on your own judgement.")
    warns = sum(c.status == "warn" for c in found.checks)
    read = f" Read the {counted(warns, 'warning')} in findings first." if warns else ""
    return "yes", f"YES: the study '{name}' can run{how}.{read} Confirm the description and the assumptions with the owner before study.run."


def _no_longer_fits(study_id: str, exc: FeaError) -> CheckOutput:
    """The answer for a study that was stored with a value the contract refuses now: it cannot run, and each such field is named."""
    about = exc.details
    fix = "study.update cannot change a study that no longer fits the contract: write it anew with study.create and this value corrected, then study.delete this one"
    blocked = [_block("damaged_study", f"{e.get('field') or 'the study'}: {e.get('message') or 'not valid'}", fix, e.get("field") or None) for e in about["errors"]]
    shown = _fit(blocked, BLOCKED_CHARS)
    return CheckOutput(
        can_run="no", verdict=f"NO: {exc.message[:1].upper()}{clip(exc.message[1:], 500)}.", study_id=study_id,
        revision=about["revision"] if isinstance(about.get("revision"), int) else 0, name=str(about.get("name") or ""), type=str(about.get("type") or ""),
        geometry_id=about["geometry_id"] if isinstance(about.get("geometry_id"), str) else None, mesh_id=None, mesh=None, blocked_by=shown, ask_owner=[], solver=None,
        description=[], check_counts={}, findings=[], assumption_counts={}, assumptions=[], not_checked_yet=[],
        notes=[f"blocked_by: the first {len(shown)} of {len(blocked)} points are shown"] if len(shown) < len(blocked) else [])


@command("study.check", summary="Say whether a study can run and why not, then describe it: assumptions, checks and the solver.",
         input=CheckArgs, output=CheckOutput, tags=("study",))
def check(ctx: Context, args: CheckArgs) -> CheckOutput:
    """Read it before every run and show the owner the description and the assumptions: they decide what the result means.
    It reads the stored records only, so it is quick; the checks that need the mesh itself run at the start of study.run. With a
    contact in the study the mesh itself is read here too, because only its nodes tell whether the two sides are joined.
    An error inside one check does not stop the answer: it becomes a point in blocked_by that names the piece of the study.
    A study that cannot run is an answer, not an error: the command ends normally, on the command line with exit code 0, so a
    script reads can_run ('yes', 'ask_owner' or 'no'). Nothing is changed and nothing is solved."""
    try:
        found = assess(ctx.workspace, args.study_id, args.mesh_id)
    except FeaError as exc:
        if exc.code != "damaged_study" or not exc.details.get("errors"):
            raise
        return _no_longer_fits(args.study_id, exc)
    stored, spec = found.stored, found.stored.spec
    can_run, verdict = _verdict(found)
    order = {"warn": 0, "info": 1}
    findings = sorted((Finding(name=c.name, status=c.status, message=c.message, hint=c.hint, where=c.subject, faces=list(c.faces)[:40])
                       for c in found.checks if c.status in order), key=lambda f: order[f.status])
    assumptions = [AssumptionRow(text=a.text, source=a.source, topic=a.topic) for a in found.assumptions]
    asks = [Ask(code=p.code, text=p.text, accept_with=f"{p.accept_with}=true") for p in found.asks]
    notes: list[str] = []

    def part(name: str, rows: list[Any], room: int, texts: bool = False) -> list[Any]:
        """The rows of one list that this answer carries: all of the list that 'detail' names, a first part of the others."""
        if args.detail == name:
            if args.offset and args.offset >= len(rows):
                raise InputError(f"there are {counted(len(rows), 'row')} of {name}, so nothing is at offset {args.offset}", code="bad_offset",
                                 hint=f"offset 0 to {max(len(rows) - 1, 0)}")
            rows, room = rows[args.offset:], DETAIL_CHARS
        elif args.detail != "summary":
            return []
        shown = _fit_texts(rows, room) if texts else _fit(rows, room)
        if len(shown) < len(rows):
            start = args.offset if args.detail == name else 0
            notes.append(f"{name}: {len(shown)} of {len(rows) + start} shown; read on with detail='{name}', offset={start + len(shown)}")
        return shown

    blocked = _fit(found.blocked, BLOCKED_CHARS)
    if len(blocked) < len(found.blocked):
        notes.append(f"blocked_by: the first {len(blocked)} of {len(found.blocked)} points are shown; the others appear once these are dealt with")
    shown_asks = _fit(asks, ASK_CHARS)
    counts = {status: sum(c.status == status for c in found.checks) for status in ("pass", "info", "warn", "fail")}
    sources = {source: sum(a.source == source for a in found.assumptions) for source in ("owner", "default", "engine")}
    return CheckOutput(
        can_run=can_run, verdict=verdict, study_id=stored.id, revision=stored.revision, name=spec.name, type=StudyType(spec.type).value,
        geometry_id=spec.geometry_id, mesh_id=found.mesh.id if found.mesh is not None else None,
        mesh=store.mesh_line(ctx.workspace, found.mesh) if found.mesh is not None else None,
        blocked_by=blocked, ask_owner=shown_asks, solver=found.solver,
        description=part("description", found.sentences, DESCRIPTION_CHARS, texts=True), check_counts=counts,
        findings=part("checks", findings, FINDINGS_CHARS), assumption_counts=sources,
        assumptions=part("assumptions", assumptions, ASSUMPTIONS_CHARS), not_checked_yet=found.not_checked, notes=notes)


# ================================================================================================== run
class RunArgs(StudyArgs):
    mesh_id: str | None = Field(None, description="The mesh to run on (mesh.list). May be left out when the study's geometry has exactly one mesh.")
    owner_accepts_failed_geometry: bool = Field(False, description=(
        "Run on a part that failed its geometry check. True only when the owner has seen why it failed and said yes. Never set it on your own judgement. "
        "The result says so."))
    owner_accepts_mesh: bool = Field(False, description=(
        "Run on a mesh whose verdict is 'ask_owner'. True only when the owner has read what the mesh says and said yes. Never set it on your own judgement."))
    owner_accepts_mesh_warnings: bool = Field(False, description=(
        "Run on a mesh of the fallback mesher that shows signs of not being the CAD part. True only when the owner has read them and said yes."))
    override_checks: list[str] = Field(default_factory=list, max_length=50, description=(
        "Names of failing checks (the 'code' in blocked_by of study.check) that the owner has read and decided to run past. "
        "Each is written into the result. Only where can_override is true there: a missing material, a part that is not held and a setting its solver refuses stop the run all the same."))
    compare_solvers: bool = Field(False, description=(
        "Solve the study a second time on the same mesh with the other solver (CalculiX, or the in-house one) and add the difference to the error bands. "
        "It takes the time of both; when the other solver cannot run the study, the card says which and why. Default: false."))
    note: str = Field("", max_length=500, description="Why this run, in a few words; kept with the result.")


class HeadlineRow(BaseModel):
    name: str = Field(description="The key in results.summary.")
    text: str = Field(description="The number with its unit and place, ready to show.")
    value: float | None = Field(description="SI units.")
    unit: str | None


class BandRow(BaseModel):
    quantity: str
    band: float | None = Field(description="Relative error band, 0.1 is 10 %; null when it is unknown.")
    text: str = Field(description="The band in words, together with every error source it leaves out. Never quote the number without the rest.")


class ConfidenceRow(BaseModel):
    status: str = Field(description="pass, warn or fail.")
    fidelity: str = Field(description="The accuracy setting of the mesh that was used.")
    headline: str
    checks: dict[str, int] = Field(description="Checks of the card by outcome: pass, warn, fail, info. The error bands have their own rows.")
    bands: list[BandRow]


class RunOutput(BaseModel):
    result_id: str = Field(description="Pass it to the results and render commands.")
    verdict: str = Field(description="How the run ended and how far the result can be trusted, in one or two sentences. Read it first.")
    study_id: str
    revision: int = Field(description="The revision of the study that was run.")
    mesh_id: str
    name: str
    type: str
    confidence: ConfidenceRow | None = Field(description="The confidence card in short; results.confidence has it in full. null: no card could be built, see 'warnings'.")
    headline: list[HeadlineRow] = Field(description="Headline numbers; results.summary has all of them with places.")
    assumptions: int = Field(description="How many assumptions the result rests on; results.confidence lists them. Pass them on with the numbers.")
    assumptions_by_source: dict[str, int] = Field(description="owner: stated by the owner. default: defaults nobody chose. engine: decided by the software.")
    warnings: int = Field(description="Checks that warn or fail: those of the confidence card, and those made on the mesh before the run.")
    warning_texts: list[str] = Field(description="The most important of them, failures first. results.confidence has all.")
    accepted: list[str] = Field(description="What ran only because the call accepted or overrode it. Say so with every number of this result.")
    solver: dict[str, Any] = Field(description=(
        "How it was solved: backend, device, linear solver, precision, sizes, and seconds: solving, grading (the confidence card) and the whole job. "
        "null: not measured."))
    notes: list[str]
    next: str


def _run_needs_gpu(args: RunArgs) -> bool:
    """Which lane a run needs; and, because the engine asks this before it queues the job, the first refusal.

    A run that the stored records already speak against is refused here, so that the caller hears it at once and no
    job waits in a lane only to fail. The registry has no hook of its own for that. The job makes the same checks again
    (the study can change while it waits) and adds those that need the mesh. A study in a workspace this process does
    not know yet (see ``find_anywhere``) is left to the job.
    """
    store.check_study_id(args.study_id)  # an id in capitals names no study: said at once, as the job would say it
    found = store.find_anywhere(args.study_id)
    if found is not None:
        try:
            _refuse_on_records(found[0], args)
        except FeaError:
            raise
        except Exception as exc:  # noqa: BLE001 - a fault in the checks must not keep a run out of the queue: the job makes them again
            log.warning("study %s could not be checked before it was queued: %s", args.study_id, exc)
    return store.wants_gpu(args.study_id, args.mesh_id, both_solvers=args.compare_solvers)


@dataclass
class Admission:
    """A study, its part and its mesh, once nothing in their records speaks against a run."""

    stored: store.StoredStudy
    geometry: Any  # StoredGeometry
    mesh: Any  # StoredMesh
    study: StudySpec  # rules settled, with the recipe of the mesh
    accepted: list[store.Point]  # what the owner said yes to


def _admit(ws: Any, args: RunArgs, *, load_cad: bool) -> Admission:
    """Refuse a run for its part, its mesh, its material names or its rules, unless the call carries the owner's yes.

    Without ``load_cad`` a rule that only the CAD shape can settle stays a rule; the job settles it."""
    stored = store.open_study(ws, args.study_id)
    spec = stored.spec
    geometry = store.geometry_of(ws, spec)
    mesh_record = store.choose_mesh(ws, spec.geometry_id, args.mesh_id)
    yes = {store.ACCEPT_GEOMETRY: args.owner_accepts_failed_geometry, store.ACCEPT_MESH: args.owner_accepts_mesh,
           store.ACCEPT_MESH_SIGNS: args.owner_accepts_mesh_warnings}
    store.settle_points([*store.geometry_points(geometry), *store.mesh_points(ws, mesh_record, spec.geometry_id)], yes)  # before anything is loaded
    store.check_material_names(spec)
    found = _settle(_with_mesh_recipe(spec, mesh_record), geometry.model, load_cad=load_cad)
    study = store.require_resolved(found) if load_cad or found.problems or found.complete else found.study
    accepted = store.settle_points([*store.geometry_points(geometry), *store.mesh_points(ws, mesh_record, spec.geometry_id, study)], yes)
    return Admission(stored, geometry, mesh_record, study, accepted)


def _refuse_on_records(ws: Any, args: RunArgs) -> None:
    """Refuse a run that study.check would answer "no" or "ask_owner" to, from the same records; nothing heavy is loaded."""
    found = _admit(ws, args, load_cad=False)
    _refuse_checks([c for c in _checks_of(found.study, geometry=found.geometry.model) if c.name not in _OWN_WORDS], args.override_checks)
    choice = store.solver_choice(found.study)
    if choice.status != "yes":
        raise NotSupportedError(f"the {choice.backend} solver cannot run this study: {choice.reason}", code=choice.code or "solver_cannot_run", hint=choice.hint)


def _with_mesh_recipe(spec: StudySpec, mesh_record: Any) -> StudySpec:
    """The study with the recipe the mesh was made with in place of its own, so that the result states the mesh that was used."""
    from pydantic import ValidationError

    recipe = mesh_record.meta.get("recipe")
    if not recipe:
        return spec
    if isinstance(mesh_record.meta.get("curved"), bool):  # what the mesher made, where it differs from what was asked
        recipe = {**recipe, "curved": mesh_record.meta["curved"]}
    try:
        return spec.model_copy(update={"mesh": type(spec.mesh).model_validate(recipe)})
    except ValidationError:
        log.warning("the recipe recorded with mesh %s does not fit the contract; the study keeps its own", mesh_record.id)
        return spec


def _as_recorded(study: StudySpec, mesh_record: Any) -> StudySpec:
    """The study with the recipe of the mesh as the record of the mesh holds it, for the runner and the assumptions.

    They compare the mesh block of the study with that record to name the settings a run did not use. ``_with_mesh_recipe`` and
    ``_settle`` change the block for the checks and the description (a rule becomes face ids, 'curved' becomes what the mesher
    made), and each such change read there as a setting given in the study that the mesh was not made with. A local size that
    the record holds as a rule is left out: the runner takes no rule, and the record of the mesh says where that size is.
    What the study itself asks of a mesh goes to the runner apart (``_mesh_asked``)."""
    from pydantic import ValidationError

    recipe = mesh_record.meta.get("recipe") if mesh_record is not None else None
    if not recipe:
        return study
    try:
        made = type(study.mesh).model_validate(recipe)
    except ValidationError:
        return study
    return study.model_copy(update={"mesh": made.model_copy(update={"refinements": [r for r in made.refinements if getattr(r.faces, "by", None) == "id"]})})


def _mesh_asked(spec: StudySpec, model: Any, mesh_record: Any) -> Any:
    """The mesh settings that the study itself holds, as stored, for the runner to compare with the record of the mesh.

    Rules are settled as far as the records go. The runner compares local sizes by face ids and leaves a rule out, so where
    the local sizes of the study are the ones the mesh was made with, they are passed as that record writes them."""
    own = _settle(spec, model, load_cad=False).study.mesh
    made = _settle(_with_mesh_recipe(spec, mesh_record), model, load_cad=False).study
    if own.refinements and not _recipe_differences(spec.model_copy(update={"mesh": own}), made, ["refinements"]):
        return own.model_copy(update={"refinements": _as_recorded(spec, mesh_record).mesh.refinements})
    return own


def _settle(spec: StudySpec, model: Any, *, load_cad: bool) -> store.Resolution:
    """The rules of a study settled on its geometry. A local mesh size whose rule cannot be settled is dropped: it only
    records how a mesh was made, and the mesh exists."""
    found = store.resolve(spec, model, load_cad=load_cad)
    loose = [p for p in (*[q.path for q in found.problems], *found.waiting) if p.startswith("mesh.refinements")]
    if loose:
        kept = [r for r in found.study.mesh.refinements if getattr(r.faces, "by", None) == "id"]
        found.study = found.study.model_copy(update={"mesh": found.study.mesh.model_copy(update={"refinements": kept})})
        found.problems = [p for p in found.problems if not p.path.startswith("mesh.refinements")]
        found.waiting = [p for p in found.waiting if not p.startswith("mesh.refinements")]
    return found


def _temperatures(ws: Any, spec: StudySpec, mesh: Any) -> Any:
    """Nodal temperatures of the stored result a thermal stress study names, or None when it names none."""
    if StudyType(spec.type) is not StudyType.THERMAL_STRESS or not spec.temperature_from:
        return None
    from fea.results import store as results

    try:
        kind = (results.result_info(ws, spec.temperature_from).get("study") or {}).get("type", "unknown")
    except NotFoundError as exc:
        raise NotFoundError(f"the study takes its temperatures from result '{spec.temperature_from}', which is not in this workspace", code="unknown_result",
                            hint="results.list shows the stored results; or remove 'temperature_from' so the temperatures are solved first") from exc
    none = InputError(f"result '{spec.temperature_from}' holds no temperature field: it is the result of a {kind} study", code="no_temperature",
                      hint="'temperature_from' must name a thermal result; results.info shows what a result holds")
    try:
        source = results.load_result(ws, spec.temperature_from, steps=None, fields=["temperature"])
    except NotFoundError as exc:  # the result is there, the field is not
        raise none from exc
    steps = [s for s in source.steps if "temperature" in s.node_fields]
    if not steps:
        raise none
    values = steps[-1].node_fields["temperature"]
    if len(values) != mesh.n_nodes:
        raise InputError(f"result '{spec.temperature_from}' has {len(values):,} nodes and the mesh of this run {mesh.n_nodes:,}: its temperatures do not fit",
                         code="temperature_mesh_mismatch", hint="run the thermal study on the same mesh, or remove 'temperature_from' so the temperatures are solved first")
    return values


def _load_temperatures(ws: Any, spec: StudySpec) -> dict[str, Any]:
    """The stored results that the study's ``temperature_result`` loads name, by id; the runner judges whether they fit."""
    from fea.results import store as results

    found: dict[str, Any] = {}
    for i, load in enumerate(spec.loads):
        if load.kind != "temperature_result" or load.result_id in found:
            continue
        try:
            kind = (results.result_info(ws, load.result_id).get("study") or {}).get("type", "unknown")
        except NotFoundError as exc:
            raise NotFoundError(f"loads[{i}] takes its temperatures from result '{load.result_id}', which is not in this workspace", code="unknown_result",
                                hint="results.list shows the stored results") from exc
        try:
            found[load.result_id] = results.load_result(ws, load.result_id, steps=None, fields=["temperature"])
        except NotFoundError as exc:  # the result is there, the field is not
            raise InputError(f"loads[{i}] takes its temperatures from result '{load.result_id}', which holds no temperature field: it is the result of a {kind} study",
                             code="no_temperature", hint="name the result of a thermal, thermal_stress or electronics_cooling study") from exc
    return found


def _refuse_checks(checks: Sequence[Any], overrides: Sequence[str]) -> list[Any]:
    """Refuse a run with failing checks that were not overridden; return the ones that were."""
    failing = [c for c in checks if c.status == "fail"]
    stop = [c for c in failing if not _can_override(c) or c.name not in overrides]
    if not stop:
        return failing
    rows = [{"name": c.name, "message": c.message, "hint": c.hint, "where": c.subject, "can_override": _can_override(c)} for c in stop]
    may = list(dict.fromkeys(r["name"] for r in rows if r["can_override"]))
    first = stop[0]
    text = f"{counted(len(stop), 'check')} failed before the run: " + " ".join(f"({i + 1}) {c.message}" for i, c in enumerate(stop[:4]))
    hint = (first.hint or "study.check describes each failing check").rstrip(". ")
    if may:
        hint += f". Only when the owner has read {'it' if len(stop) == 1 else 'them'} and decides to run anyway: override_checks={may}"
    raise InputError(clip(text, 1800), code="preflight_failed", hint=clip(hint, 700), details={"checks": rows})


def _call_runner(mesh: Any, study: StudySpec, materials: dict[int, Any], *, progress: Callable[[float, str], None], cancel: Callable[[], None],
                 geometry: Any, temperature: Any, mesh_report: dict[str, Any], temperatures: dict[str, Any] | None = None,
                 quality: Any = None, earlier: dict[str, Any] | None = None, mesh_asked: Any = None, compare_solvers: bool = False) -> Any:
    """``run_study`` with the keywords this version of it has. ``mesh_asked``: the mesh settings of the study as stored; ``study``
    carries the recipe of the mesh in their place, so only this tells the runner which of them the mesh was not made with."""
    from fea.studies.run import run_study

    known = inspect.signature(run_study).parameters
    wanted = {"progress": progress, "cancel": cancel, "geometry": geometry, "mesh_report": mesh_report}
    if temperature is not None:
        wanted["temperature"] = temperature
    if temperatures:
        wanted["temperatures"] = temperatures
    if quality is not None:
        wanted["quality"] = quality
    if earlier:
        wanted["earlier"] = earlier
    if mesh_asked is not None:
        wanted["mesh_asked"] = mesh_asked
    if compare_solvers:
        wanted["compare_solvers"] = True
    return run_study(mesh, study, materials, **{name: value for name, value in wanted.items() if name in known})


def _earlier_results(ws: Any, study: StudySpec, n_elements: int) -> tuple[dict[str, Any], str | None]:
    """The stored results on coarser meshes that the card of this run is compared with, by id, and a sentence on those left out.

    ``fea.studies.evidence.stored_series`` finds the results of the same part and study. Two kinds are left out here: one made with
    other solver settings, and one whose elements are not at least ``SERIES_SIZE_RATIO`` times larger than those of this run and of
    the next finer mesh that is compared, taken from the finest downwards: meshes that close give no convergence band. Only the
    counts are known, so only they are said: with local refinement two meshes of nearly one count need not be alike.
    A fault in the look-up is said: it never stops a run.
    """
    try:
        from fea.studies.evidence import stored_series

        kept: dict[str, Any] = {}
        left_out, finer, of, apart = [], n_elements, "the mesh of this run", SERIES_SIZE_RATIO ** 3
        for result_id, result in sorted(stored_series(ws, study, n_elements).items(), key=lambda item: -int(item[1].provenance.n_elements or 0)):
            count, solver = int(result.provenance.n_elements or 0), SolverOptions.model_validate((result.study or {}).get("solver") or {})
            if solver != study.solver:
                differs = [name for name in SolverOptions.model_fields if getattr(solver, name) != getattr(study.solver, name)]
                left_out.append(f"'{result_id}' ({count:,} elements; other solver settings: {listed(differs)})")
            elif count * apart > finer:
                left_out.append(f"'{result_id}' ({count:,} elements; {of} has {finer:,}, less than {apart:.1f} times as many: too few more for a convergence band)")
            else:
                kept[result_id], finer, of = result, count, f"the mesh of '{result_id}', which is compared,"
        return kept, f"Not compared with this result to judge its mesh: {'; '.join(left_out)}." if left_out else None
    except Exception as exc:  # noqa: BLE001 - earlier results only add to the card: whatever is wrong with them must not cost this run
        log.warning("the earlier results of study '%s' could not be read: %s", study.name, exc)
        return {}, f"This result was compared with no other mesh, because the earlier results could not be read ({clip(str(exc) or type(exc).__name__, 200)})."


def _quality_report(mesh_record: Any, mesh: Any, spec: StudySpec) -> Any:
    """The quality report stored with the mesh, for the card; None when it is not of this mesh or had other limits (it is then made anew)."""
    from fea.mesh.quality import MeshQuality, QualityThresholds
    from fea.studies.describe import StudyFacts

    try:
        report = MeshQuality.model_validate(mesh_record.meta.get("quality"))
    except ValueError:  # no report, or one of another version
        return None
    same = (report.n_nodes, report.n_tets, report.n_tris) == (mesh.n_nodes, mesh.n_tets, mesh.n_tris) and report.thresholds == QualityThresholds()
    return report if same and StudyFacts(spec, mesh=mesh).has_face_areas({row.face: row.area for row in report.faces}) else None


def _mesh_report(ws: Any, mesh_record: Any) -> dict[str, Any]:
    """What the mesh store says of the mesh, as plain data for the confidence card."""
    about = store.mesh_summary(ws, mesh_record)
    return {"mesh_id": mesh_record.id, "mesher": mesh_record.mesher, "usable": about["usable"], "verdict": str(about["verdict"]),
            "ask_owner": [str(t) for t in about["ask_owner"]], "warnings": [str(t) for t in about["warnings"]]}


def _accepted_lines(points: Sequence[store.Point], overridden: Sequence[Any]) -> list[str]:
    lines = [f"Accepted by the owner for this run ({p.accept_with}): {clip(p.text, 400)}" for p in points]
    lines += [f"Run past a failing check by the owner's decision ({c.name}): {clip(c.message, 400)}" for c in overridden]
    return lines


@command("study.run", summary="Run a study on a mesh as a job and store the result with its confidence card.",
         input=RunArgs, output=RunOutput, long_running=True, read_only=False, destructive=False, gpu_for=_run_needs_gpu, tags=("study",))
def run(ctx: Context, args: RunArgs) -> RunOutput:
    """A job with progress that can be cancelled; a cancelled run stores nothing. Ask study.check first. The run refuses a part that
    failed its geometry check, a mesh whose verdict is 'ask_owner' or that shows signs of not being the part, and a failing check,
    unless this call carries the owner's decision; what was accepted is written into the result and onto its confidence card.
    A run that stops before its end (a limit load, an explicit run that turns unstable) is a failed job; its error says where it
    stopped and names the result that holds what was reached.
    The answer gives the result id, the verdict of the confidence card, headline numbers and how many assumptions and warnings
    the result carries. Every run adds a new result; nothing is overwritten."""
    began = time.perf_counter()
    ws = ctx.workspace
    ctx.progress(0.01, "settling the rules of the study on the part")
    admitted = _admit(ws, args, load_cad=True)
    stored, geometry, mesh_record, settled, accepted = admitted.stored, admitted.geometry, admitted.mesh, admitted.study, admitted.accepted
    spec, model = stored.spec, geometry.model
    ctx.check_cancelled()

    ctx.progress(0.03, "loading the mesh")
    from fea.core.mesh import Mesh

    mesh = Mesh.load(mesh_record.folder / "mesh.h5")
    temperature, temperatures = _temperatures(ws, settled, mesh), _load_temperatures(ws, settled)
    ctx.check_cancelled()
    ctx.progress(0.05, "checking the study on the mesh")
    # the quality report made with the mesh spares the check its largest cost; it is used only if it is of this mesh
    checks = _checks_of(settled, mesh=mesh, geometry=model, mesh_checks=mesh_record.meta.get("quality"))
    checks += [c for c in (_mesh_settings_finding(ws, spec, model, mesh_record, stored.record.get("mesh_written")), _size_finding(ws, mesh_record)) if c is not None]
    overridden = _refuse_checks(checks, args.override_checks)
    materials = store.material_map(settled, strict=True, body_ids=[int(b) for b in mesh.body_ids()])
    ctx.check_cancelled()

    lines = _accepted_lines(accepted, overridden)
    gate_note = store.gate_note(geometry)  # for the answer; the confidence card reads the same from the mesh record's verdict
    # the mesh block as the record of the mesh writes it: see _as_recorded
    run_spec = _as_recorded(settled, mesh_record).model_copy(update={"assumptions": [*settled.assumptions, *lines]})

    def progress(fraction: float | None, message: str = "") -> None:
        ctx.progress(None if fraction is None else SOLVE_FROM + (SOLVE_TO - SOLVE_FROM) * min(max(float(fraction), 0.0), 1.0), message)

    not_passed = [c for c in checks if c.status in ("warn", "fail")]

    def keep(result: Any, *, complete: bool = True) -> str:
        """Store a result with what this run knows about it, and write down that the study has it."""
        from fea.results import store as results

        _keep_findings(result, not_passed)
        result.summary = {
            **(result.summary or {}),
            "run": {"study_id": stored.id, "study_revision": stored.revision, "mesh_id": mesh_record.id, "geometry_id": spec.geometry_id, "note": args.note,
                    "accepted": [{"code": p.code, "argument": p.accept_with, "text": p.text} for p in accepted],
                    "overridden_checks": [{"name": c.name, "message": c.message} for c in overridden]},
            "preflight": {"counts": {status: sum(c.status == status for c in checks) for status in ("pass", "info", "warn", "fail")},
                          "not_passed": [{"name": c.name, "status": c.status, "message": c.message, "hint": c.hint, "where": c.subject} for c in not_passed]},
        }
        result_id = results.save_result(ws, result, mesh, mesh_id=mesh_record.id)
        store.note_run(ws, stored.id, result_id, {"at": store.now_text(), "revision": stored.revision, "mesh_id": mesh_record.id, "complete": complete,
                                                  "status": result.confidence.status if result.confidence is not None else None})
        return result_id

    earlier, left_out = _earlier_results(ws, run_spec, mesh.n_tets)
    ctx.progress(SOLVE_FROM, "solving")
    try:
        result = _call_runner(mesh, run_spec, materials, progress=progress, cancel=ctx.check_cancelled, geometry=model, temperature=temperature, temperatures=temperatures,
                              mesh_report=_mesh_report(ws, mesh_record), quality=_quality_report(mesh_record, mesh, settled), earlier=earlier,
                              mesh_asked=_mesh_asked(spec, model, mesh_record), compare_solvers=args.compare_solvers)
    except JobCancelled:
        raise  # a cancelled run stores nothing, whatever it had reached
    except FeaError as exc:
        ctx.progress(SOLVE_TO, "the run stopped early: storing what it reached")
        _keep_partial(exc, settled, keep)
        raise
    ctx.check_cancelled()

    ctx.progress(SOLVE_TO, "storing the result")
    card = result.confidence
    if left_out and card is not None:  # with the result, too: the card alone would say that there is nothing to compare with
        from fea.core.results import Check

        card.checks.append(Check(name="mesh_series_left_out", status="info", kind="note", message=left_out))
    result_id = keep(result)
    ctx.progress(0.97, "reading the headline numbers")
    headline, notes = _headline(ws, result_id, card, summary=result.summary, supported=bool(settled.supports))
    warning_texts, n_warnings = _warnings(result, not_passed, {c.name for c in overridden})
    by_source = {source: sum(a.source == source for a in _assumptions(result)) for source in ("owner", "default", "engine")}
    p = result.provenance
    seconds = {name: round(p.timings[key], 3) if p.timings.get(key) is not None else None for name, key in (("seconds_solving", "total"), ("seconds_grading", "confidence"))}
    solver = js({"backend": p.backend, "device": p.device, "linear_solver": p.linear_solver, "precision": p.precision, "nodes": p.n_nodes,
                 "elements": p.n_elements, "unknowns": p.n_dof, **seconds, "seconds_in_all": round(time.perf_counter() - began, 3)})
    unused = [name for name in args.override_checks if name not in {c.name for c in overridden}]
    if unused:
        notes.append(f"override_checks named {listed(unused)}, which did not fail: nothing was overridden for {'it' if len(unused) == 1 else 'them'}")
    notes += [clip(left_out, 600)] if left_out else []
    notes += [clip(str(n), 300) for n in p.notes[:6]]
    if gate_note:
        notes.insert(0, gate_note)
    ctx.progress(1.0, "done")
    return RunOutput(
        result_id=result_id, verdict=_run_verdict(result, lines), study_id=stored.id, revision=stored.revision, mesh_id=mesh_record.id, name=spec.name,
        type=StudyType(spec.type).value, confidence=_confidence_row(card), headline=headline, assumptions=sum(by_source.values()),
        assumptions_by_source=by_source, warnings=n_warnings, warning_texts=warning_texts, accepted=lines, solver=solver, notes=notes,
        next=f"results.confidence result_id='{result_id}' has the full card with every assumption; results.summary every number; render.field a picture.")


def _keep_findings(result: Any, not_passed: Sequence[Any]) -> None:
    """Write the findings of ``KEPT_WITH_RESULT`` onto the result and its card, so that the stored result says them and not only the
    answer of this run. A card that passed becomes a card with a warning: that is what the finding is."""
    from fea.core.results import Check

    card = result.confidence
    unused = next((c for c in (card.checks if card is not None else result.checks) if c.name == CARD_UNUSED), None)
    for found in not_passed:
        if found.name not in KEPT_WITH_RESULT or found.status != "warn" or _on_card(found, unused):
            continue
        check = Check(name=found.name, status="warn", kind="note", message=f"{found.message} {found.hint or ''}".strip(),
                      details={"where": found.subject} if found.subject else None)
        for checks in ([result.checks] if card is None else [result.checks, card.checks]):
            if not any(c.name == check.name and c.message == check.message for c in checks):
                checks.append(check)
        if card is not None and card.status == "pass":
            card.status = "warn"


def _stop_point(summary: dict[str, Any], study: StudySpec) -> dict[str, Any]:
    """How far a run that stopped early came: the quantity ('load factor', 'time'), the value reached and the value asked for."""
    quantity, target = summary.get("reached_quantity"), summary.get("target")
    if quantity == "time" and target is None and study.transient is not None:
        target = study.transient.duration
    return {"quantity": quantity, "value": summary.get("reached"), "target": target}


def _stop_text(point: dict[str, Any]) -> str:
    """That in words: 'at load factor 0.8321 of 1', 'at time 1.2e-05 s of 4e-05 s'."""
    if not isinstance(point["value"], (int, float)):
        return "before its end"
    unit = " s" if point["quantity"] == "time" else ""
    of = f" of {point['target']:.4g}{unit}" if isinstance(point["target"], (int, float)) else ""
    return f"at {point['quantity'] or 'progress'} {point['value']:.4g}{unit}{of}"


def _keep_partial(exc: FeaError, study: StudySpec, keep: Callable[..., str]) -> None:
    """Store the partial result that the error of an early stop carries, and make the error say where it is and how far it goes.

    The error keeps its type and code, so the job still ends as failed: the study was not solved as asked. An error
    without a partial result, or with one that holds no step, is left as it is."""
    from fea.core.results import ResultSet

    partial = getattr(exc, "partial", None)
    if not isinstance(partial, ResultSet) or not partial.steps:
        return
    point = _stop_point(partial.summary or {}, study)
    where = _stop_text(point)
    try:
        result_id = keep(partial, complete=False)
    except Exception:  # noqa: BLE001 - why the run stopped matters more than a result that could not be stored
        log.exception("the partial result of a run that stopped early could not be stored")
        exc.message = f"The run stopped {where}: {exc.message}"
        return
    grade = f", graded {partial.confidence.status.upper()} on its confidence card" if partial.confidence is not None else ""
    exc.message = (f"The run stopped {where}: {exc.message.rstrip('. ')}. What it reached is stored as result '{result_id}'{grade}: "
                   "it is not the answer to the study as asked.")
    exc.hint = f"results.summary and render.field with result_id='{result_id}' show what was reached" + (f". About the stop: {exc.hint}" if exc.hint else "")
    exc.details = {"result_id": result_id, "stopped_at": point, **(exc.details or {})}


def _assumptions(result: Any) -> list[Any]:
    card = result.confidence
    rows = card.assumptions if card is not None and card.assumptions else result.assumptions
    return [a for a in rows if a.topic != "scope"]


def _whole_sentences(text: str, room: int) -> str:
    """The text when it fits in ``room`` characters, else its leading whole sentences that do, with ' ...' for what is left out.
    A text is never cut inside a sentence: a first sentence longer than the room is kept whole."""
    text = text.strip()
    if len(text) <= room:
        return text
    # a sentence ends before a capital, a digit or an opening bracket, which leaves 'e.g. the' and '1.3 times' whole; a clause ends at ';'
    ends = [m.end() for m in re.finditer(r"[.!?](?=\s+[A-Z0-9(\[\"'])|;(?=\s)", text)]
    cut = max((e for e in ends if e <= room), default=ends[0] if ends else len(text))
    return text if cut >= len(text) else text[:cut].rstrip(";") + " ..."


def _held_by_yielding(summary: dict[str, Any] | None, peak: float) -> bool:
    """Whether the largest von Mises stress of a result is the one that yielding allows: material has yielded, and the peak is
    at the limit which the yield stress or the integration points set for a body (``summary['yield_limit']`` of the engines)."""
    record = (summary or {}).get("yield_limit")
    if not isinstance(record, dict) or not record.get("yielded"):
        return False
    limits = [float(v) for v in (record.get("limit") or {}).values() if isinstance(v, (int, float)) and v > 0]
    return (summary or {}).get("peak_stress_source") == "integration_points" or any(abs(peak - v) <= AT_YIELD_LIMIT * v for v in limits)


def _band_rows(card: Any) -> list[BandRow]:
    rows = []
    others = getattr(card, "other_errors", None) or {}
    for quantity, band in card.error_band.items():
        name = quantity.replace("_", " ")
        text = f"{name}: band unknown" if band is None else f"{name}: within about {100 * band:.2g} %"
        how = card.error_band_method.get(quantity)
        if how:
            text += f" ({_whole_sentences(how.removeprefix('unknown: '), METHOD_CHARS)})"
        for other in others.get(quantity) or []:
            span = f" (it moves the value between {other['low']:.4g} and {other['high']:.4g} {other.get('unit', '')})".replace(" )", ")") \
                if other.get("low") is not None and other.get("high") is not None else ""
            text += f"; not counting {clip(str(other.get('text') or other.get('source') or 'another error source'), 300)}{span}"
        rows.append(BandRow(quantity=quantity, band=band, text=text))
    for quantity in others:
        if quantity not in card.error_band:
            texts = "; ".join(clip(str(o.get("text") or o.get("source")), 300) for o in others[quantity])
            rows.append(BandRow(quantity=quantity, band=None, text=f"{quantity.replace('_', ' ')}: no band; error sources: {texts}"))
    return rows


def _confidence_row(card: Any) -> ConfidenceRow | None:
    if card is None:
        return None
    try:
        from fea.studies.confidence import headline

        text = headline(card)
    except Exception as exc:  # noqa: BLE001 - the card is another module's: its text must not cost the answer
        log.warning("the headline of the confidence card could not be written: %s", exc)
        text = f"Confidence status: {card.status}."
    rows = [c for c in card.checks if c.kind != "error_band"]  # as the headline of the card counts them: gates and notes
    counts = {status: sum(c.status == status for c in rows) for status in ("pass", "warn", "fail", "info")}
    return ConfidenceRow(status=card.status, fidelity=card.fidelity, headline=text, checks=counts, bands=_band_rows(card))


#: Checks whose warning says most about whether the numbers can be used; among findings of one status they are told first.
_TOLD_FIRST = ("stress_peak", "buckling_yield", "buckling_mode_place", "equilibrium", "energy_balance", "solver_residual", "rigid_body_restraint", "geometry_gate", "mesh_verdict")


def _weight(check: Any) -> tuple[bool, int]:
    """Sort key: failures before warnings, and within each the checks of ``_TOLD_FIRST`` in that order."""
    return check.status != "fail", _TOLD_FIRST.index(check.name) if check.name in _TOLD_FIRST else len(_TOLD_FIRST)


def _told(check: Any) -> str:
    """The message of a check, led by what it means where its own words come to that last."""
    details = getattr(check, "details", None) or {}
    if check.name == "fidelity" and check.status == "warn" and int(details.get("convergence_meshes") or 0) < 2 and not details.get("error_estimate"):
        return (f"Only one mesh was run, so the error that the mesh leaves is not known. A second run on a mesh with elements at least {SERIES_SIZE_RATIO:g} times "
                f"smaller or larger gives the card two to compare. {check.message}")
    return check.message


def _on_card(finding: Any, unused: Any) -> bool:
    """Whether the card's row on settings that were not used names every setting of this finding of before the run: told once then.

    A finding that names more stays (mesh.fidelity 'accurate' is the default, so only the study record knows that it was asked for)."""
    if unused is None or finding.name not in SETTING_FINDINGS:
        return False
    if finding.name == "mesh_settings_not_used":
        names = set(re.findall(r"mesh\.(\w+)", finding.message))
    else:
        names = {str(finding.subject).rsplit(".", 1)[-1]} if finding.subject else set()
    on_card = " ".join(str(name) for name in ((unused.details or {}).get("settings") or {}))
    return bool(names) and all(name in on_card for name in names)


def _warnings(result: Any, preflight: Sequence[Any], overridden: set[str] = frozenset()) -> tuple[list[str], int]:
    """The warnings and failures of the run and of the checks before it: the most important texts, and how many there are.

    Every check of the card that warns or fails is counted, the notes too (one mesh only, settings that were not used): the
    card counts them, and an answer that left them out would show a card with a warning and no warning."""
    card = result.confidence
    graded = [c for c in card.checks if c.kind != "error_band"] if card is not None else result.checks  # the bands have their own rows
    after = [c for c in graded if c.status in ("fail", "warn")]
    seen = {c.name for c in after}
    unused = next((c for c in after if c.name == CARD_UNUSED), None)
    # the mesh engine's own quality findings ("mesh.<name>") are graded again on the card
    rows = [*after, *(c for c in preflight if c.name not in seen and not (card is not None and c.name.startswith("mesh.")) and not _on_card(c, unused))]
    rows.sort(key=_weight)

    def label(c: Any) -> str:
        return "FAIL, run past by the owner's decision" if c.name in overridden and c.status == "fail" else c.status.upper()

    return [clip(f"{label(c)}: {_told(c)}", WARNING_CHARS) for c in rows[:WARNINGS_LISTED]], len(rows)


def _run_verdict(result: Any, accepted: Sequence[str]) -> str:
    card = result.confidence
    tail = (f" It ran only because {counted(len(accepted), 'point')} {'was' if len(accepted) == 1 else 'were'} accepted or overridden: "
            "see 'accepted'.") if accepted else ""
    if card is None:
        return "The run finished and the result is stored, but no confidence card could be built: treat its numbers as not graded." + tail
    worst = min((c for c in card.checks if c.status in ("fail", "warn")), key=_weight, default=None)
    if card.status == "fail":
        return clip(f"The run finished, but the result FAILED its checks. {_told(worst) if worst else ''}".strip(), 700) + tail
    if card.status == "warn":
        return clip(f"The run finished with warnings to read before any number is used. {_told(worst) if worst else ''}".strip(), 700) + tail
    return "The run finished and the result passed its checks." + tail


#: Headline numbers that are read off the stress peak, and so share the card's judgement of it.
_FROM_PEAK_STRESS = ("von_mises_max", "safety_factor_min")
#: Headline numbers in the order they are shown, with the words that go before each.
_HEADLINE = (("displacement_max", "Largest displacement"), ("von_mises_max", "Largest von Mises stress"), ("safety_factor_min", "Smallest safety factor"),
             ("temperature_max", "Highest temperature"), ("temperature_min", "Lowest temperature"), ("plastic_strain_max", "Largest plastic strain"),
             ("mass", "Mass"))


def _headline(ws: Any, result_id: str, card: Any = None, *, summary: dict[str, Any] | None = None, supported: bool = True) -> tuple[list[HeadlineRow], list[str]]:
    """Headline numbers of the stored result, computed as results.summary computes them.

    ``summary`` is the run's own summary: with a rigid wall it holds the largest force the wall carried. ``supported``: whether
    the study has a support; without one there is no reaction force to show, and a row of zeros would read as 'nothing pushed'."""
    from fea.commands._resultio import open_result, value_text
    from fea.results.query import result_summary

    notes: list[str] = []
    try:
        res = open_result(ws, result_id)
        data = js(result_summary(res.lazy_result(), res.mesh, res.strength_materials))
    except Exception as exc:  # noqa: BLE001 - the result is stored; its numbers can still be read with results.summary
        log.warning("the headline numbers of %s could not be computed: %s", result_id, exc)
        return [], [f"the headline numbers could not be computed here ({type(exc).__name__}); results.summary reads them from the stored result"]
    rows: list[HeadlineRow] = []
    peak = next((c for c in card.checks if c.name == "stress_peak" and c.status in ("warn", "fail")), None) if card is not None else None
    for key, words in _HEADLINE:
        entry = data.get(key)
        if not isinstance(entry, dict) or entry.get("value") is None:
            continue
        unit = str(entry.get("unit") or "")
        text = f"{words} {value_text(entry['value'], unit, key)}"
        where = entry.get("faces")
        if where:
            text += f" on face {listed(where, 4)}"
        if entry.get("step") is not None and (data.get("steps") and len(data["steps"]) > 1):
            text += f" (step {entry['step']})"
        if key in _FROM_PEAK_STRESS and peak is not None:
            text += f"; the confidence card grades the peak stress {peak.status.upper()}, so read warning_texts before using this number"
        elif key == "von_mises_max" and entry["value"] and _held_by_yielding(summary, float(entry["value"])):
            # never 'it may keep rising as the mesh is refined': the material has yielded there and carries no more
            text += "; the material has yielded there, which holds this stress: with more load or a finer mesh the plastic strain grows, not the stress"
        elif key == "von_mises_max" and entry["value"] and (entry.get("singularity") or {}).get("likely_singular"):
            text += "; it likely sits on a singularity, so it may keep rising as the mesh is refined"
        rows.append(HeadlineRow(name=key, text=text + ".", value=entry["value"], unit=unit or None))
    critical = data.get("critical_load")
    if critical:  # with several loads there is no single number: the text has each of them
        rows.append(HeadlineRow(name="critical_load", text=f"Critical load: {critical['text']}.", value=critical["value"], unit=critical["unit"] if critical["value"] is not None else None))
    for key, words, unit in (("frequencies", "Natural frequencies", "Hz"), ("load_factors", "Buckling load factors", "")):
        entry = data.get(key)
        values = entry.get("value") if isinstance(entry, dict) else None
        if values:
            shown = ", ".join(f"{v:.5g}" for v in values[:VALUES_LISTED]) + (f" and {len(values) - VALUES_LISTED} more" if len(values) > VALUES_LISTED else "")
            rows.append(HeadlineRow(name=key, text=f"{words}: {shown}{' ' + unit if unit else ''}.", value=values[0], unit=unit or None))
    wall = (summary or {}).get("wall_force_max")
    if isinstance(wall, dict) and isinstance(wall.get("value"), (int, float)):
        if isinstance(wall.get("time"), (int, float)):
            name = f"rigid wall '{wall['wall']}'" if wall.get("wall") else "the rigid wall"
            said = f"Largest force on {name} {value_text(wall['value'], 'N', 'wall_force_max')} at t = {wall['time']:.4g} s"
            if isinstance(wall.get("window"), (int, float)) and wall["window"] > 0:  # the value is a mean, and the spike beside it is named as one
                said += f", averaged over {wall['window']:.3g} s"
                if isinstance(wall.get("peak"), (int, float)) and wall["peak"] != wall["value"]:
                    said += f"; the largest single record is {value_text(wall['peak'], 'N', 'wall_force_max')}, one instant of the contact"
            elif wall.get("window") is not None:
                said += ": the one record of the wall force there is, so not an average"
            said += "."
        else:  # nothing touched it: the engine's own sentence says so
            said = str(wall.get("text") or f"No force on rigid wall '{wall.get('wall')}' during the run.")
        rows.append(HeadlineRow(name="wall_force_max", text=said, value=float(wall["value"]), unit="N"))
    total = ((data.get("reactions") or {}).get("total") or {}) if supported else {}
    if total.get("value") and all(v is not None for v in total["value"]):
        largest = max(abs(v) for v in total["value"])
        parts = ", ".join(f"{0.0 if abs(v) < REACTION_ZERO * largest else v:.4g}" for v in total["value"])  # rounding noise reads as a load that is not there
        last = (data.get("steps") or [{}])[-1]
        when = ""
        if last.get("kind") == "time" and isinstance(last.get("value"), (int, float)):  # the summary takes the reactions of the last step
            explicit = ((res.info.get("study") or {}).get("transient") or {}).get("scheme") == "explicit"
            when = f" at the last stored time, t = {last['value']:.4g} s" + (": one instant of an explicit run, not a mean over time" if explicit else "")
        rows.append(HeadlineRow(name="reactions", text=f"Total reaction force ({parts}) {total.get('unit') or 'N'} in x, y, z{when}.", value=None, unit=total.get("unit")))
    notes += [clip(str(n), 300) for n in (data.get("notes") or [])[:4]]
    return rows[:HEADLINE_ROWS], notes
