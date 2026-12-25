"""Results commands: list, describe, query, export and delete stored results.

Every number comes with its unit. ``step`` is the step's position counted from 0, the same in every command
and in the SQL tables; the solver's own numbering is only shown as ``solver_index`` by ``results.info``.
Module import stays light: NumPy, HDF5, DuckDB and VTK are imported inside the handlers.
"""

from __future__ import annotations

import json
import logging
import re
import shutil
import threading
import time
import uuid
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from fea.commands._resultio import (
    BODIES_DOC,
    DIFFERS_LIST_CHARS,
    FACES_DOC,
    FIELD_DOC,
    NODAL_SUMS,
    STEP_DOC,
    Args,
    BodyIds,
    FaceIds,
    Length,
    NamedField,
    OpenResult,
    Point,
    ResultArgs,
    RunFacts,
    Singularity,
    Spot,
    StepArgs,
    StepRef,
    forget_mesh,
    int_ranges,
    js,
    listed,
    open_result,
    run_facts,
    spread,
    unit_times_area,
    unit_times_volume,
    value_text,
)
from fea.core.errors import FeaError, InputError, NotFoundError
from fea.engine.registry import Context, command

log = logging.getLogger(__name__)

# ------------------------------------------------------------ named constants (the owner may change them)
#: Most results one ``results.list`` call returns.
LIST_MAX = 500
#: An MCP client gets no text copy of an answer whose JSON is longer than this (``fea.interfaces.mcp``), so the
#: defaults below stay under it and the descriptions say from which size on an answer goes over.
TEXT_ANSWER_CHARS = 20_000
#: Most step rows ``results.info`` returns.
INFO_MAX_STEPS = 80
#: Longest JSON text of one ``meta`` entry of a step that ``results.info`` shows, and of all of them together.
INFO_META_CHARS = 400
INFO_META_TOTAL_CHARS = 6000
#: Per-step rows ``results.summary`` returns by default.
SUMMARY_STEP_ROWS = 10
#: Default smallest distance between two hot spots, as a fraction of the model's bounding-box diagonal.
HOT_SPOT_SEPARATION_FRACTION = 0.05
#: Most hot spots, probe points and line samples in one call.
TOP_MAX = 50
PROBE_MAX_POINTS = 1000
LINE_MAX_SAMPLES = 1001
#: ``results.sql``: rows returned by default and at most, longest run time, memory and threads.
SQL_DEFAULT_ROWS = 100
SQL_MAX_ROWS = 1000
SQL_TIMEOUT_S = 30.0
SQL_MEMORY_LIMIT = "4GB"
SQL_THREADS = 8
#: Fields whose peaks grow without limit at a sharp inner corner; ``results.extreme`` judges those peaks.
SINGULAR_BASES = ("stress", "strain", "strain_energy_density", "plastic_strain", "safety_factor")

TABLES_DIR = "tables"
EXPORTS_DIR = "exports"
#: Longest time ``results.export_vtu`` may take in the render helper (s); half a million nodes take about 1 s.
EXPORT_TIMEOUT_S = 300.0
TABLES_MANIFEST = "tables.json"
#: A half-written tables folder this old (s) belongs to a job that was killed; the next ``results.tables`` removes it.
TABLES_ABANDONED_S = 3600.0

Kind = Literal["max", "min", "abs_max"]


# ---------------------------------------------------------------------------------------------- list


class ListArgs(Args):
    limit: int = Field(50, ge=1, le=LIST_MAX, description=(
        "Most results to return, newest first. Above about 28 an MCP client that reads only text gets no copy; study_id shortens the list, too."))
    study_id: str | None = Field(None, description=(
        "Only the runs of this stored study, to follow what each change did. An id that no stored result and no stored study has is refused."))
    study_type: str | None = Field(None, description=(
        "Only results of this study type: static, modal, buckling, thermal, thermal_stress, nonlinear_static, quasi_static, dynamic or "
        "electronics_cooling. Another word is refused."))


class ListEntry(RunFacts):
    n_steps: int = Field(description="Load cases, modes, increments or time points stored.")
    step_kinds: list[str]
    n_nodes: int
    stored_fields: list[str] = Field(description="Fields on disk; many more are derived from them, see results.info.")
    confidence_status: str | None = Field(description="pass, warn, fail or info from the confidence card; null when the result has no card.")
    size_bytes: int


class ListOutput(BaseModel):
    results: list[ListEntry]
    total: int = Field(description="Results that match, before 'limit' was applied.")


@command("results.list", summary="List the stored results, newest first: study and revision, load, mesh, and what each run changed.",
         input=ListArgs, output=ListOutput, tags=("results",))
def list_results(ctx: Context, args: ListArgs) -> ListOutput:
    """Start here to find a result_id. Runs of one study differ in 'revision', 'load', 'mesh_id' and 'backend';
    'differs' says in words what a run changed against the one before it, 'compared_to'. Then use results.summary for
    the headline numbers and results.info for the steps and fields."""
    from fea.results import store

    stored = store.list_results(ctx.workspace)
    of_study: dict[str, list[dict[str, Any]]] = {}
    for e in stored:
        of_study.setdefault(e["study_id"] or "", []).append(e)
    _check_filters(ctx, args, [s for s in reversed(of_study) if s])
    records: dict[str, dict[str, Any]] = {}  # each is read once, although the next run is compared with it

    def read(result_id: str) -> dict[str, Any]:
        if result_id not in records:
            records[result_id] = store.result_info(ctx.workspace, result_id)
        return records[result_id]

    entries: list[ListEntry] = []
    total = 0
    for e in reversed(stored):
        if args.study_id is not None and e["study_id"] != args.study_id:
            continue
        if args.study_type is None and len(entries) >= args.limit:
            total += 1
            continue
        try:
            info = read(e["result_id"])
        except (FeaError, OSError):  # deleted since it was listed
            continue
        study = info.get("study") or {}
        if args.study_type is not None and study.get("type") != args.study_type:
            continue
        total += 1
        if len(entries) >= args.limit:
            continue
        entries.append(ListEntry(
            **run_facts(ctx.workspace, info, runs=of_study.get(e["study_id"] or "", []), read=read, limit=DIFFERS_LIST_CHARS),
            n_steps=e["n_steps"], step_kinds=e["step_kinds"], n_nodes=e["n_nodes"],
            stored_fields=[*e["node_fields"], *e["elem_fields"]], confidence_status=_card_status(info), size_bytes=e["size_bytes"]))
    return ListOutput(results=entries, total=total)


#: What an id of another kind is, by the prefix the stores give it.
OTHER_IDS = {"res": "a result", "geo": "a geometry", "mesh": "a mesh", "job": "a job"}


def _check_filters(ctx: Context, args: ListArgs, with_results: list[str]) -> None:
    """Refuse a filter that can match nothing: a study type that does not exist, or the id of a study that neither a stored result
    nor the study store knows. An empty list would read as 'this study has no runs'. ``with_results``: the studies of the stored
    results, the one that ran last first."""
    if args.study_type is not None:
        from fea.core.study import StudyType

        types = [t.value for t in StudyType]
        if args.study_type not in types:
            raise InputError(f"unknown study type {args.study_type!r}", code="unknown_study_type", hint=f"study types: {', '.join(types)}")
    if args.study_id is None:
        return
    from fea.commands._studyio import check_study_id, record_folders

    check_study_id(args.study_id)
    if args.study_id in with_results or any(d.name == args.study_id for d in record_folders(ctx.workspace)):
        return
    other = OTHER_IDS.get(args.study_id.split("_", 1)[0])
    what = f"'{args.study_id}' is the id of {other}, not of a study" if other else f"no study '{args.study_id}' in this workspace"
    hint = (f"studies with stored results, the one that ran last first: {listed(with_results, 20)}" if with_results
            else "no stored result names a study; study.list shows the studies")
    raise NotFoundError(what, code="unknown_study", hint=hint)


def _card_status(info: dict[str, Any]) -> str | None:
    card = info.get("confidence") or (info.get("summary") or {}).get("confidence")
    return card.get("status") if isinstance(card, dict) else None


# ---------------------------------------------------------------------------------------------- info


class StepRow(StepRef):
    solver_index: int = Field(description="The solver's own number for the step; commands use 'step', not this.")
    meta: dict[str, Any] = Field(description="Other numbers the solver stored for the step, e.g. effective mass of a mode or a converged flag.")


class FieldGroup(BaseModel):
    steps: str = Field(description="Step numbers these fields are available on, e.g. '0-5, 8'.")
    fields: list[str] = Field(description="Names to pass as 'field'. results.fields gives their units and meaning.")


class MeshFacts(BaseModel):
    mesh_id: str | None
    n_nodes: int
    n_elements: int
    element_type: str = Field(description="TET10: tetrahedra with a node in the middle of each edge.")
    bbox_min: list[float] = Field(description="Smallest x, y, z in m.")
    bbox_max: list[float] = Field(description="Largest x, y, z in m.")
    body_ids: list[int]
    n_faces: int
    face_ids: str = Field(description="CAD face ids in the mesh as ranges, e.g. '1-6'.")


class InfoOutput(RunFacts):
    n_steps: int
    steps: list[StepRow] = Field(description=f"At most {INFO_MAX_STEPS} rows, evenly spaced; see notes when some are left out.")
    fields: list[FieldGroup] = Field(description="Every field that can be read, grouped by the steps that have it.")
    stored_fields: list[str] = Field(description="Fields on disk, from which the others are derived.")
    stored_precision: str | None = Field(description="Number format of the fields on disk; float32 keeps about 7 digits.")
    mesh: MeshFacts
    materials: dict[str, str] = Field(description="Body id -> material name, from the stored study.")
    numbers: dict[str, Any] = Field(description=(
        "Numbers of the run that are in no field, as in results.summary: critical_load of a buckling result; heat_by_convection, heat_by_radiation and "
        "heat_by_own_conditions of a cooling result; max_von_mises_over_time of an explicit run. Empty for most results."))
    provenance: dict[str, Any] = Field(description="Solver, precision, residual, timings (s) and versions. A null number was not finite.")
    check_counts: dict[str, int] = Field(description="Stored checks by status; results.confidence lists them.")
    has_confidence_card: bool
    has_tables: bool = Field(description="True when results.sql can be used without running results.tables first.")
    size_bytes: int = Field(description="Size of the field file.")
    notes: list[str]


@command("results.info", summary="What a stored result holds: steps, readable fields, mesh, materials and how it was made.",
         input=ResultArgs, output=InfoOutput, tags=("results",))
def info(ctx: Context, args: ResultArgs) -> InfoOutput:
    """Use it to learn the step numbers, the field names and the face and body ids that the other results and render
    commands take, and which run of its study the result is. Of the result values it has only those that are in no field ('numbers');
    results.summary has them all."""
    res = open_result(ctx.workspace, args.result_id)
    doc = res.info
    groups: dict[tuple[str, ...], list[int]] = {}
    for pos in range(res.n_steps):
        groups.setdefault(tuple(res.field_names(pos)), []).append(pos)
    notes = list(res.material_notes)
    if res.n_steps > INFO_MAX_STEPS:
        notes.append(f"{INFO_MAX_STEPS} of {res.n_steps} steps are listed, evenly spaced; every step number from 0 to {res.n_steps - 1} is valid")
    lo, hi = res.mesh.bbox()
    counts: dict[str, int] = {}
    for c in doc.get("checks") or []:
        counts[c["status"]] = counts.get(c["status"], 0) + 1
    faces = [int(f) for f in res.mesh.face_ids()]
    rows, room = [], INFO_META_TOTAL_CHARS
    for pos in spread(res.n_steps, INFO_MAX_STEPS):
        meta = _short_meta(doc["steps"][pos].get("meta") or {}) if room > 0 else {}
        room -= len(json.dumps(meta)) if meta else 0
        if meta and room <= 0:  # none after the first that does not fit
            meta = {}
            notes.append(f"'meta' is left out from step {pos} on to keep the answer short; it is in the SQL table 'steps'")
        rows.append(StepRow(**res.step_ref(pos).model_dump(), solver_index=doc["steps"][pos]["index"], meta=meta))
    notes += _unused_notes(doc)
    return InfoOutput(
        **run_facts(ctx.workspace, doc), n_steps=res.n_steps,
        steps=rows,
        fields=[FieldGroup(steps=int_ranges(v), fields=list(k)) for k, v in groups.items()],
        stored_fields=[*sorted(doc["fields"]["node_fields"]), *sorted(doc["fields"]["elem_fields"])],
        stored_precision=doc["storage"].get("float_dtype"),
        mesh=MeshFacts(mesh_id=doc["mesh"].get("mesh_id"), n_nodes=res.mesh.n_nodes, n_elements=res.mesh.n_tets, element_type="TET10",
                       bbox_min=js(lo), bbox_max=js(hi), body_ids=[int(b) for b in res.mesh.body_ids()], n_faces=len(faces), face_ids=int_ranges(faces)),
        materials={str(b): m.name for b, m in sorted(res.materials.items())}, numbers=_numbers(res),
        provenance=js(doc["provenance"]), check_counts=counts, has_confidence_card=_card_status(doc) is not None,
        has_tables=(_tables_dir(res) / TABLES_MANIFEST).is_file(), size_bytes=doc["storage"]["size_bytes"], notes=list(dict.fromkeys(notes)))


def _numbers(res: OpenResult) -> dict[str, Any]:
    """The numbers of a run that no field holds, in the words of results.summary."""
    from fea.results.loads import critical_load
    from fea.results.query import run_numbers

    out = run_numbers(res.info.get("summary") or {})
    factors = [s["value"] for s in res.info["steps"] if s["kind"] == "buckling_mode" and (s["value"] or 0.0) > 0]
    load = critical_load(res.study, min(factors)) if factors else None
    return js({"critical_load": load, **out}) if load is not None else js(out)


def _short_meta(meta: dict[str, Any]) -> dict[str, Any]:
    """The step's extra numbers; an entry with a long text form is replaced by its length."""
    out = {}
    for key, value in js(meta).items():
        size = len(json.dumps(value))
        out[key] = value if size <= INFO_META_CHARS else f"left out here, {size} characters; it is in the 'meta' column of the SQL table 'steps'"
    return out


# ------------------------------------------------------------------------------------------- summary


class SummaryArgs(ResultArgs):
    max_step_rows: int = Field(SUMMARY_STEP_ROWS, ge=0, le=1000, description=(
        "Most per-step rows to return in summary.steps. With more steps, evenly spaced ones are kept, the last included."))


class SummaryOutput(RunFacts):
    summary: dict[str, Any] = Field(description=(
        "Headline numbers as {value, unit, step, node, coordinates (m), faces, bodies}. Which keys exist depends on the study: "
        "mass, volume, centre_of_mass, displacement_max, velocity_max, acceleration_max, von_mises_max (with a 'singularity' judgement), "
        "principal_max, principal_min, "
        "safety_factor_min, temperature_max, temperature_min, plastic_strain_max, reactions (per support), load_balance (forces), "
        "moment_balance (moments about the point it names), heat_balance, "
        "strain_energy, frequencies (Hz), load_factors, critical_load (a buckling result: the applied load times the lowest positive "
        "factor, in words and per load), heat_by_convection, heat_by_radiation and heat_by_own_conditions (a cooling result: what leaves "
        "the part each way, and the share of it that the study's own conditions carry), max_von_mises_over_time (an explicit run: the highest stress at its "
        "stored times), energy_history (first, last and extreme value of each energy of a dynamic run), "
        "and 'steps' with one row per step. 'step' and 'index' are step numbers counted from 0; peaks on time steps also carry "
        "'time' (s). null means the number is not defined."))
    notes: list[str] = Field(description="Warnings and what was left out. Read these before quoting a number.")


@command("results.summary", summary="Headline numbers of a result with units and places: peaks, reactions, balance, modes, mass.",
         input=SummaryArgs, output=SummaryOutput, tags=("results",))
def summary(ctx: Context, args: SummaryArgs) -> SummaryOutput:
    """The first thing to read after a run. Maxima are taken over every step that is not a mode shape; mode and buckling
    steps give frequencies and load factors, and buckling the critical load. Everything is computed from the stored
    fields. 'differs' says what this run changed against the one before it. Read results.confidence before relying on
    the numbers."""
    from fea.results.query import result_summary

    res = open_result(ctx.workspace, args.result_id)
    # steps are renumbered by position, so 'step' in the summary is the number the other commands take
    data = js(result_summary(res.lazy_result(), res.mesh, res.strength_materials))
    notes = list(dict.fromkeys([*(data.pop("notes", None) or []), *res.material_notes]))
    data.pop("study", None)
    if "safety_factor_min" in data:
        notes.append(res.strength_note("safety_factor"))
    singular = (data.get("von_mises_max") or {}).get("singularity") or {}
    if singular.get("likely_singular"):
        notes.append("the von Mises peak likely sits on a singularity: " + "; ".join(r["text"] for r in singular["reasons"]))
    rows = data.get("steps")
    if rows and len(rows) > args.max_step_rows:
        data["steps"] = [rows[i] for i in spread(len(rows), args.max_step_rows)]
        notes.append(f"{len(data['steps'])} of {len(rows)} per-step rows are shown; raise max_step_rows for more")
    notes += _unused_notes(res.info)
    if _card_status(res.info) is None:
        notes.append("this result has no confidence card, so these numbers are not graded")
    return SummaryOutput(**run_facts(ctx.workspace, res.info), summary=data, notes=list(dict.fromkeys(notes)))


#: Name of the check that lists the settings of the study that the run did not use (``fea.studies.run.CHECK_UNUSED``).
CHECK_UNUSED = "settings_not_used"
#: Checks stored with a result that say a setting of the study had no effect: the run's own, and the two findings from before the
#: run that study.run writes onto the result (``fea.commands.study.KEPT_WITH_RESULT``).
CHECKS_UNUSED = (CHECK_UNUSED, "amplitude_unused", "mesh_settings_not_used")


def _unused_notes(info: dict[str, Any]) -> list[str]:
    """What the result says about settings of the study that had no effect: the messages of those checks, from the result or its card."""
    card = info.get("confidence") or (info.get("summary") or {}).get("confidence") or {}
    stored = [*(info.get("checks") or []), *((card.get("checks") or []) if isinstance(card, dict) else [])]
    return list(dict.fromkeys(c["message"] for c in stored if isinstance(c, dict) and c.get("name") in CHECKS_UNUSED and c.get("message")))


# ---------------------------------------------------------------------------------------- confidence


class ConfidenceOutput(BaseModel):
    result_id: str
    has_card: bool = Field(description="False: nobody graded this result, so quote its numbers only as ungraded.")
    status: str | None = Field(description="pass, warn, fail or info; null without a card.")
    text: str = Field(description="The card as plain text, ready to show: status, facts, checks, error bands, assumptions.")
    card: dict[str, Any] | None = Field(description=(
        "The card as data: status, fidelity, error_band (quantity -> relative error, 0.1 is 10 %, null when unknown), "
        "error_band_method, other_errors (quantity -> error sources the band leaves out; quote them with the band), checks, "
        "assumptions, scope."))
    checks: list[dict[str, Any]] = Field(description="Without a card: the checks stored with the result. Empty when 'card' has them.")
    assumptions: list[dict[str, Any]] = Field(description="Without a card: the stored assumptions. Empty when 'card' has them.")


@command("results.confidence", summary="How far to trust a result: its confidence card with checks, error bands and assumptions.",
         input=ResultArgs, output=ConfidenceOutput, tags=("results",))
def confidence(ctx: Context, args: ResultArgs) -> ConfidenceOutput:
    """Read it before quoting any number, and pass its warnings and assumptions on. A result stored without a card says
    so, and its stored checks and assumptions are listed instead."""
    from fea.results import store
    from fea.studies.confidence import card_from_result, card_text

    res = open_result(ctx.workspace, args.result_id)
    stored = store.load_result(ctx.workspace, res.result_id, steps=[])
    card = stored.confidence
    if card is None and _card_status(res.info) is not None:
        card = card_from_result(stored)
    if card is not None:
        return ConfidenceOutput(result_id=res.result_id, has_card=True, status=card.status, text=card_text(card),
                                card=js(card.model_dump(mode="json")), checks=[], assumptions=[])
    lines = ["No confidence card is stored with this result, so its numbers are not graded and have no error bands."]
    for title, rows in (("Stored checks", [f"{c.status.upper()}: {c.message}" for c in stored.checks]),
                        ("Stored assumptions", [f"{a.text} (from the {a.source})" for a in stored.assumptions])):
        lines += ["", f"{title} ({len(rows)}):", *(f"- {r}" for r in rows)] if rows else ["", f"{title}: none."]
    return ConfidenceOutput(result_id=res.result_id, has_card=False, status=None, text="\n".join(lines), card=None,
                            checks=js([c.model_dump(mode="json") for c in stored.checks]),
                            assumptions=js([a.model_dump(mode="json") for a in stored.assumptions]))


# -------------------------------------------------------------------------------------------- fields


def _ask_for_result(schema: dict[str, Any]) -> None:
    """The schema asks for ``result_id``, so that the command line takes it by place as the sister commands do
    (``fea results fields res_...``). Without one, or with null, the command still answers with every name."""
    schema["required"] = ["result_id"]


class FieldsArgs(Args):
    model_config = ConfigDict(extra="forbid", json_schema_extra=_ask_for_result)

    result_id: str | None = Field(None, description=(
        "The result whose fields to list, with the units for that step. null, or nothing on the command line: every name there is."))
    step: int | None = Field(None, ge=0, description=STEP_DOC + " Used only with result_id.")


class FieldRow(BaseModel):
    name: str = Field(description="Pass this as 'field'.")
    label: str
    unit: str = Field(description="SI unit; '1' is dimensionless. Mode shapes have relative units.")
    shape: str = Field(description=(
        "scalar, vector or tensor; ip_scalar or ip_tensor for one per integration point of the element. Extremes, lines and pictures need a scalar."))
    location: Literal["node", "element"]
    description: str


class FieldsOutput(BaseModel):
    result_id: str | None
    step: StepRef | None = Field(description="The step the list is for; null when no result was given.")
    fields: list[FieldRow]
    notes: list[str]


@command("results.fields", summary="Field names with units and meaning, for all results or for one step of one result.",
         input=FieldsArgs, output=FieldsOutput, tags=("results",))
def fields(ctx: Context, args: FieldsArgs) -> FieldsOutput:
    """Names are '<field>' or '<field>.<part>': stress.von_mises, stress.p1 (largest principal), stress.xx,
    displacement.magnitude, displacement.z, temperature, heat_flux.magnitude, safety_factor. Tensor parts are
    xx, yy, zz, xy, yz, zx in global axes; strain shear is the tensor component, half the engineering shear."""
    from fea.results import derive

    if args.result_id is None:
        if args.step is not None:
            raise InputError("'step' needs a result_id", hint="leave out step, or name the result")
        return FieldsOutput(result_id=None, step=None, fields=[_field_row(derive.field_info(n)) for n in derive.FIELDS],
                            notes=["a result has only the fields its study produced; give result_id to see them"])
    res = open_result(ctx.workspace, args.result_id)
    pos = res.pick_step(args.step)
    bare = res.bare_step(pos)
    rows = [_field_row(derive.field_info(n, step_kind=bare.kind)) for n in res.field_names(pos)]
    unread = sorted(set([*bare.node_fields, *bare.elem_fields]) - {r.name for r in rows})
    notes = list(res.material_notes)
    if unread:
        notes.append(f"stored but without a name here, so only in the field file, results.export_vtu and, without a unit, the tables of results.tables: {', '.join(unread)}")
    return FieldsOutput(result_id=res.result_id, step=res.step_ref(pos), fields=rows, notes=notes)


def _field_row(info: dict[str, Any]) -> FieldRow:
    return FieldRow(**{k: info[k] for k in ("name", "label", "unit", "shape", "location", "description")})


# ----------------------------------------------------------------------------------- extreme and top


class ExtremeArgs(StepArgs):
    field: str = Field(description=FIELD_DOC + " Must be a scalar.")
    kind: Kind = Field("max", description="max, min, or abs_max (largest magnitude, sign kept in the value). Use min for a safety factor.")
    faces: FaceIds | None = Field(None, description=FACES_DOC)
    bodies: BodyIds | None = Field(None, description=BODIES_DOC)


class FieldOutput(BaseModel):
    """What every field query says about the field."""

    result_id: str
    step: StepRef
    field: str
    label: str
    unit: str = Field(description="SI unit of every value here unless a field says otherwise; '1' is dimensionless.")


class ExtremeOutput(FieldOutput):
    kind: Kind
    extreme: Spot
    singularity: Singularity | None = Field(description="Set for stress, strain and safety-factor peaks at a node; null for other fields.")
    notes: list[str]


@command("results.extreme", summary="The largest or smallest value of a field and where it is, with a singularity warning for stress.",
         input=ExtremeArgs, output=ExtremeOutput, tags=("results",))
def extreme(ctx: Context, args: ExtremeArgs) -> ExtremeOutput:
    """Limit the search with faces or bodies. Values are nodal, so a stress is an average over the elements at the node.
    When singularity.likely is true the peak keeps rising as the mesh is refined: read the stress a short distance away
    with results.probe or results.line."""
    res = open_result(ctx.workspace, args.result_id)
    f, spots, notes = _ranked_spots(res, args, n=1, separation=0.0)
    singular = None
    if _judge_peak(f):
        singular = res.singularity(spots[0].node, f.step)  # type: ignore[arg-type]
    return ExtremeOutput(**_about(res, f), kind=args.kind, extreme=spots[0], singularity=singular, notes=notes)


class TopArgs(ExtremeArgs):
    n: int = Field(10, ge=1, le=TOP_MAX, description="How many places to return, most extreme first.")
    min_separation: Length | None = Field(None, description=(
        "Smallest distance between two places: a number in m, or text with units such as '2 mm'. Default: "
        f"{HOT_SPOT_SEPARATION_FRACTION:.0%} of the model's diagonal. 0 ranks all nodes, which mostly lists neighbours of one peak."))


class HotSpot(Spot):
    rank: int = Field(description="1 is the most extreme.")
    likely_singular: bool | None = Field(description="True: likely an unbounded peak, see reasons. null: not judged for this field.")
    reasons: list[str]


class TopOutput(FieldOutput):
    kind: Kind
    min_separation: float = Field(description="Distance used, in m.")
    spots: list[HotSpot]
    notes: list[str]


@command("results.top", summary="The distinct hot spots of a field, ranked, each with its place and a singularity warning.",
         input=TopArgs, output=TopOutput, tags=("results",))
def top(ctx: Context, args: TopArgs) -> TopOutput:
    """Places closer than min_separation count as one hot spot. Fewer than n come back when the part is too small to
    hold that many. Use it to see whether the second-highest stress, away from a singular corner, is the one that matters."""
    res = open_result(ctx.workspace, args.result_id)
    separation = args.min_separation
    if separation is None:
        lo, hi = res.mesh.bbox()
        separation = HOT_SPOT_SEPARATION_FRACTION * float(((hi - lo) ** 2).sum() ** 0.5)
    if separation < 0:
        raise InputError("min_separation must not be negative")
    f, spots, notes = _ranked_spots(res, args, n=args.n, separation=separation)
    judged = _judge_peak(f)
    rows = []
    for i, s in enumerate(spots):
        singular = res.singularity(s.node, f.step) if judged else None  # type: ignore[arg-type]
        rows.append(HotSpot(**s.model_dump(), rank=i + 1, likely_singular=singular.likely if singular else None,
                            reasons=singular.reasons if singular else []))
    if len(rows) < args.n:
        notes.append(f"only {len(rows)} places at least {value_text(separation, 'm')} apart have a value")
    return TopOutput(**_about(res, f), kind=args.kind, min_separation=separation, spots=rows, notes=notes)


def _about(res: OpenResult, f: NamedField) -> dict[str, Any]:
    return {"result_id": res.result_id, "step": f.ref, "field": f.name, "label": f.label, "unit": f.unit}


def _judge_peak(f: NamedField) -> bool:
    return f.location == "node" and not f.relative and f.name.split(".")[0] in SINGULAR_BASES


def _field_notes(res: OpenResult, f: NamedField) -> list[str]:
    """Limits that apply to any number read from this field."""
    notes = []
    if f.relative:
        notes.append("a mode shape has no physical amplitude: only the pattern and the ratios mean something")
    if f.name.startswith("safety_factor"):
        notes.append(res.strength_note(f.name))
    return notes


def _ranked_spots(res: OpenResult, args: ExtremeArgs, *, n: int, separation: float) -> tuple[NamedField, list[Spot], list[str]]:
    """The field, its ``n`` most extreme places (at least one) and the notes that go with them."""
    import numpy as np

    from fea.results import query

    faces, bodies = res.check_faces(args.faces), res.check_bodies(args.bodies)
    f = res.scalar(args.field, res.pick_step(args.step), also=("reaction_force",))
    notes = _field_notes(res, f)
    undefined = int((~np.isfinite(f.values)).sum())
    if undefined:
        notes.append(f"{undefined} of {f.values.size} {f.location}s have no defined value and were skipped")
        notes += res.undefined_heat_note(f, np.flatnonzero(~np.isfinite(f.values)))
    if f.location == "element":
        found = _element_spots(res, f, args.kind, faces, bodies, n, separation)
        notes.append("values are per element; the place given is the element's centre")
    else:
        rows = query.top_n(res.mesh, f.values, n, kind=args.kind, faces=faces, bodies=bodies, min_separation=separation or None)
        found = [Spot(text=f.text(r["value"]), **{k: r[k] for k in ("value", "node", "coordinates", "faces", "bodies")}) for r in rows]
    if not found:
        raise InputError(f"'{f.name}' has no defined value in the selection", code="empty_selection",
                         hint="the faces and bodies may share no node, or the field is undefined there")
    return f, found, notes


def _element_spots(res: OpenResult, f: NamedField, kind: Kind, faces, bodies, n: int, separation: float) -> list[Spot]:
    """``query.top_n`` for a field stored per element; ``faces`` selects the elements with a side on them."""
    import numpy as np

    mesh, v = res.mesh, np.asarray(f.values, dtype=np.float64)
    key = {"max": v, "min": -v, "abs_max": np.abs(v)}[kind].copy()
    key[~np.isfinite(v)] = -np.inf
    if faces is not None:
        key[~np.isin(np.arange(mesh.n_tets), mesh.tri_tet[mesh.face_tris(faces)])] = -np.inf
    if bodies is not None:
        key[~np.isin(mesh.tet_body, bodies)] = -np.inf
    centres = mesh.nodes[mesh.tets[:, :4]].mean(axis=1)
    picked: list[int] = []
    while len(picked) < n:
        i = int(np.argmax(key))
        if not np.isfinite(key[i]):
            break
        picked.append(i)
        key[i] = -np.inf
        if separation:
            key[((centres - centres[i]) ** 2).sum(axis=1) <= separation**2] = -np.inf
    return [Spot(value=js(v[i]), text=f.text(float(v[i])), element=i, coordinates=js(centres[i]),
                 faces=sorted({int(x) for x in mesh.tri_face[mesh.tri_tet == i]}), bodies=[int(mesh.tet_body[i])]) for i in picked]


# ------------------------------------------------------------------------------------ probe and line


class ProbeArgs(StepArgs):
    fields: list[str] = Field(min_length=1, max_length=20, description="Field names, scalars, vectors or tensors, e.g. ['stress.von_mises', 'displacement'].")
    points: list[Point] = Field(min_length=1, max_length=PROBE_MAX_POINTS, description=(
        "Points (x, y, z) in the undeformed model: numbers in m, or text with units, e.g. [['20 mm', '5 mm', 0]]. "
        "Above about 150 points the answer is too long for a client that reads text."))


class ProbedField(BaseModel):
    field: str
    label: str
    unit: str
    components: list[str] | None = Field(description="Order of the numbers of a vector or tensor; null for a scalar.")


class NearestNode(BaseModel):
    node: int
    coordinates: list[float] = Field(description="m")
    distance: float = Field(description="From the point to the node, m.")


class ProbePoint(BaseModel):
    point: list[float] = Field(description="Position in m.")
    inside: bool = Field(description="False: the point is outside the mesh and every value is null.")
    values: dict[str, float | list[float | None] | None] = Field(description="Field name -> value in that field's unit; null outside the mesh or where undefined.")
    nearest: NearestNode | None = Field(None, description="Only for a point outside: the closest mesh node.")


class ProbeOutput(BaseModel):
    result_id: str
    step: StepRef
    fields: list[ProbedField]
    points: list[ProbePoint]
    n_outside: int
    notes: list[str]


@command("results.probe", summary="Field values at given points inside the part, interpolated in the elements.",
         input=ProbeArgs, output=ProbeOutput, tags=("results",))
def probe(ctx: Context, args: ProbeArgs) -> ProbeOutput:
    """Points are in the coordinates of the undeformed model. Values use the element shape functions, so they are as
    exact as the solution at that place. A point outside the mesh gives null, never a guess, and names the nearest node."""
    import numpy as np

    res = open_result(ctx.workspace, args.result_id)
    pos = res.pick_step(args.step)
    names = list(dict.fromkeys(args.fields))
    loaded = [res.field(n, pos) for n in names]
    for f in loaded:
        if f.location != "node":
            raise InputError(f"'{f.name}' is stored per element and cannot be interpolated to a point", code="not_a_node_field",
                             hint="results.extreme and results.volume read it")
    points = np.asarray(args.points, dtype=np.float64)
    locator = res.locator()
    where = locator.locate(points)
    values = [js(locator.interpolate(f.values, where)) for f in loaded]
    rows = []
    nearest = _nearest_nodes(res, points[~where.found])
    for i, p in enumerate(points):
        inside = bool(where.found[i])
        row = ProbePoint(point=js(p), inside=inside, values={f.name: v[i] if inside else None for f, v in zip(loaded, values, strict=True)})
        if not inside:
            node, distance = next(nearest)
            row.nearest = NearestNode(node=node, coordinates=js(res.mesh.nodes[node]), distance=distance)
        rows.append(row)
    n_outside = int((~where.found).sum())
    notes = list(dict.fromkeys(n for f in loaded for n in _field_notes(res, f)))
    if n_outside:
        notes.append(f"{n_outside} of {len(rows)} points are outside the mesh; coordinates are in m unless given with a unit")
    return ProbeOutput(result_id=res.result_id, step=res.step_ref(pos), points=rows, n_outside=n_outside, notes=notes,
                       fields=[ProbedField(field=f.name, label=f.label, unit=f.unit, components=_components(f)) for f in loaded])


def _components(f: NamedField) -> list[str] | None:
    from fea.core.results import STRESS_COMPONENTS

    return {"vector": ["x", "y", "z"], "tensor": list(STRESS_COMPONENTS)}.get(f.shape)


def _nearest_nodes(res: OpenResult, points):
    """(node, distance in m) for each point, as an iterator."""
    if not len(points):
        return iter(())
    from scipy.spatial import cKDTree

    distance, node = cKDTree(res.mesh.nodes).query(points)
    return iter([(int(n), float(d)) for n, d in zip(node, distance, strict=True)])


class LineArgs(StepArgs):
    field: str = Field(description=FIELD_DOC + " Must be a scalar.")
    start: Point = Field(description="First point (x, y, z): numbers in m, or text with units such as '2 mm'.")
    end: Point = Field(description="Last point, in the same form.")
    n: int = Field(51, ge=2, le=LINE_MAX_SAMPLES, description="Evenly spaced samples, both ends included. Above about 600 the answer is too long for a client that reads text.")


class LineSample(BaseModel):
    distance: float = Field(description="Distance from the start in m.")
    value: float
    text: str


class LineOutput(FieldOutput):
    start: list[float] = Field(description="m")
    end: list[float] = Field(description="m")
    length: float = Field(description="Length of the line in m.")
    distance: list[float] = Field(description="Distance of each sample from the start in m.")
    values: list[float | None] = Field(description="Field at each sample; null where the line is outside the part or the field is undefined.")
    maximum: LineSample | None = Field(description="Largest sample; null when no sample has a value.")
    minimum: LineSample | None
    n_outside: int = Field(description="Samples outside the mesh, e.g. in a hole.")
    notes: list[str]


@command("results.line", summary="Sample a field along a straight line through the part, for example through a wall.",
         input=LineArgs, output=LineOutput, tags=("results",))
def line(ctx: Context, args: LineArgs) -> LineOutput:
    """Use it to see how a stress falls away from a corner or how temperature drops through a wall. Coordinates are those
    of the undeformed model. The maximum and minimum are over the samples, not over the whole line."""
    from fea.results.query import sample_line

    res = open_result(ctx.workspace, args.result_id)
    f = res.scalar(args.field, res.pick_step(args.step))
    if f.location != "node":
        raise InputError(f"'{f.name}' is stored per element and cannot be sampled along a line", code="not_a_node_field",
                         hint="results.extreme and results.volume read it")
    if args.start == args.end:
        raise InputError("start and end are the same point", hint="use results.probe for one point")
    out = sample_line(res.mesh, f.values, args.start, args.end, args.n, locator=res.locator())
    distance, values = js(out["distance"]), js(out["values"])
    known = [(v, d) for v, d in zip(values, distance, strict=True) if v is not None]
    n_outside = int(out["outside"].size)
    notes = _field_notes(res, f)
    if n_outside:
        notes.append(f"{n_outside} of {args.n} samples are outside the mesh")
    undefined = args.n - len(known) - n_outside
    if undefined:
        notes.append(f"{undefined} of {args.n} samples are inside the part but the field has no defined value there")

    def sample(pair: tuple[float, float] | None) -> LineSample | None:
        return None if pair is None else LineSample(distance=pair[1], value=pair[0], text=f.text(pair[0]))

    return LineOutput(**_about(res, f), start=list(args.start), end=list(args.end), length=distance[-1], distance=distance, values=values,
                      maximum=sample(max(known, key=lambda k: k[0], default=None)), minimum=sample(min(known, key=lambda k: k[0], default=None)),
                      n_outside=n_outside, notes=notes)


# ---------------------------------------------------------------------------------- face and volume


class FaceArgs(StepArgs):
    field: str = Field(description=(
        "Field name. A scalar gives average, integral, minimum and maximum; 'heat_flux' also gives the heat leaving in W; "
        "'reaction_force' gives the resultant force and moment of the supports on these faces; 'reaction_heat' gives a sum in W."))
    faces: FaceIds | dict[str, Any] = Field(description=(
        "The faces to treat as one surface: a list of CAD face ids such as [2, 5] (results.info lists them), or a rule as loads and "
        "supports take it, such as {'by': 'id', 'ids': [2]} or {'by': 'plane', 'normal': [0, 0, 1], 'offset': 0}. A rule is read on "
        "the geometry of the result's study; 'faces' in the answer are the ids it picked."))
    about: Point = Field((0.0, 0.0, 0.0), description="Point the moment is taken about, for 'reaction_force': numbers in m, or text with units.")


class FaceOutput(FieldOutput):
    faces: list[int]
    area: float = Field(description="Area of the faces in m^2, curvature included.")
    components: list[str] | None = Field(description="Order of the numbers of a vector or tensor; null for a scalar.")
    average: float | list[float | None] | None = Field(None, description="Area-weighted average in 'unit'; null for a nodal sum such as a reaction.")
    integral: float | list[float | None] | None = Field(None, description="Integral over the area in integral_unit; null for a nodal sum.")
    integral_unit: str | None = None
    minimum: float | None = Field(None, description="Smallest nodal value on the faces (scalars only).")
    maximum: float | None = Field(None, description="Largest nodal value on the faces (scalars only).")
    outward_flux: float | None = Field(None, description="For heat_flux: heat leaving the part through the faces in W; negative when heat enters.")
    outward_flux_source: str | None = Field(None, description=(
        "What outward_flux rests on. 'condition': the film, radiation or given heat flow on the faces, integrated over them, which is "
        "exact for the solved temperatures. 'recovered_flux': the recovered nodal heat flux, an estimate. 'mixed': some faces of each."))
    outward_flux_error: float | None = Field(None, description=(
        "For an estimate: how far the recovered flux is off, in W, over all the faces it is the only number for (they are named in the "
        "text). null when the number is not an estimate, or when its error is not known."))
    force: list[float | None] | None = Field(None, description="For reaction_force: resultant the supports put on the part through these faces, N.")
    moment: list[float | None] | None = Field(None, description="For reaction_force: moment of those forces about 'about', N*m.")
    about: list[float] | None = Field(None, description="Point the moment is taken about, m.")
    total: float | None = Field(None, description="For reaction_heat: heat the fixed temperatures put in through these faces, W; null when it is undefined at a node.")
    text: str = Field(description="The main number in words.")
    notes: list[str]


@command("results.face", summary="Average, integral, heat flow or reaction force of a field over chosen faces.",
         input=FaceArgs, output=FaceOutput, tags=("results",))
def face(ctx: Context, args: FaceArgs) -> FaceOutput:
    """What comes back follows from the field, see 'field'. Reactions are sums of nodal forces: a node on the edge between
    two faces counts once for the faces you name together, but would count in each if you asked for them one by one."""
    import numpy as np

    from fea.results import query

    res = open_result(ctx.workspace, args.result_id)
    faces = res.check_faces(_face_ids(ctx, res, args.faces)) or []
    f = res.field(args.field, res.pick_step(args.step), also=("temperature", "reaction_heat") if args.field == "heat_flux" else ())
    if f.location != "node":
        raise InputError(f"'{f.name}' is stored per element and cannot be integrated over a face", code="not_a_node_field",
                         hint="results.volume averages it over bodies; results.extreme takes faces")
    mesh = res.mesh
    nodes = mesh.face_nodes(faces)
    here = f.values[nodes]
    defined = np.isfinite(here).reshape(nodes.size, -1).all(axis=1)
    out = FaceOutput(**_about(res, f), faces=faces, area=query.face_area(mesh, faces), components=_components(f), text="", notes=_field_notes(res, f))
    where = f"face {listed(faces)}" if len(faces) == 1 else f"faces {listed(faces)}"
    base = f.name.split(".")[0]
    if base == "reaction_force":
        if f.name != base:
            raise InputError("reactions are summed as a vector", hint="use field 'reaction_force'; the answer has x, y and z")
        r = query.face_resultant(mesh, f.values, faces, about=args.about)
        out.force, out.moment, out.about = js(r["force"]), js(r["moment"]), list(args.about)
        size = float(np.linalg.norm(here.sum(axis=0)))
        out.text = f"the supports push on the part with {value_text(size, 'N')} through {where}"
        if size > 0:
            out.text += f", direction ({', '.join(f'{c / size:.3f}' for c in r['force'])})"
        elif size == 0:
            out.notes.append("no reaction on these faces: they carry no support, or its reaction is zero")
    elif base in NODAL_SUMS:
        out.total = js(here.sum())
        out.text = f"{value_text(out.total, f.unit)} enters the part through {where}" if out.total is not None else f"the heat through {where} is undefined on this step"
        if not defined.all():
            if defined.any():
                out.notes.append(f"the {int(defined.sum())} other nodes add up to {value_text(float(here[defined].sum()), f.unit)}")
            out.notes += res.undefined_heat_note(f, nodes[~defined])
    else:
        integral = query.face_integral(mesh, f.values, faces)
        out.integral, out.integral_unit = js(integral), unit_times_area(f.unit)
        out.average = js(np.asarray(integral) / out.area)
        if f.shape == "scalar":
            v = here[defined]
            if v.size:
                out.minimum, out.maximum = float(v.min()), float(v.max())
            out.text = f"average {f.label.lower()} on {where}: {f.text(out.average)}"  # type: ignore[arg-type]
        else:
            out.text = f"average {f.label.lower()} on {where}: ({', '.join(f.text(c) for c in out.average)})"  # type: ignore[union-attr]
        if f.name == "heat_flux":
            flow = query.face_heat_flow(mesh, res.study, f.step, faces, backend=(res.info.get("provenance") or {}).get("backend") or "")
            out.outward_flux, out.outward_flux_source, out.outward_flux_error = flow["outflow"], flow["source"], flow.get("error")
            out.text, said = _heat_flow_text(flow, where)
            out.notes.append(said)
    if not defined.all():
        out.notes.insert(0, f"the field has no defined value at {int((~defined).sum())} of the {nodes.size} nodes on these faces, so its sum and average are null")
    return out


def _face_ids(ctx: Context, res: OpenResult, faces: list[int] | dict[str, Any]) -> list[int]:
    """The face ids of a list or of a rule. A rule other than a list of ids is read on the stored geometry of the result's study.

    The rule is checked here and not in the arguments: its models bring the unit library with them, which a command module
    does not load before it is called."""
    if isinstance(faces, list):
        return faces
    from pydantic import ValidationError

    from fea.commands._geometryio import open_geometry, pick_faces
    from fea.core.geometry import FacesById, FaceSelector
    from fea.engine.registry import input_error

    class Rule(BaseModel):
        faces: FaceSelector

    try:
        rule = Rule.model_validate({"faces": faces}).faces
    except ValidationError as exc:
        raise input_error(exc, Rule, command="results.face") from exc
    if isinstance(rule, FacesById):
        if not rule.ids:
            raise InputError("the rule lists no face ids", code="no_faces", hint="name at least one face, such as {'by': 'id', 'ids': [2]}")
        return list(rule.ids)
    geometry_id = res.study.get("geometry_id") or ((res.info.get("summary") or {}).get("run") or {}).get("geometry_id")
    try:
        if not geometry_id:
            raise NotFoundError("the result names no geometry")
        model = open_geometry(ctx.workspace, geometry_id).model
    except FeaError as exc:
        raise InputError(f"a face rule is read on the geometry of the result's study, and that is not in this workspace: {exc.message}",
                         code="no_geometry_for_rule",
                         hint=f"give the face ids as a list; this result has faces {int_ranges(int(f) for f in res.mesh.face_ids())}") from exc
    return pick_faces(model, rule)


#: A heat flow below this share of the numbers beside it is the round-off of a zero and is written as 'nothing'.
ROUND_OFF_SHARE = 1.0e-6


def _heat_flow_text(flow: dict[str, Any], where: str) -> tuple[str, str]:
    """The heat through faces in words, and the note on what the number rests on (``fea.results.query.face_heat_flow``)."""
    size = value_text(flow["outflow"], "W")
    if flow["source"] == "condition":
        return (f"{size} leaves the part through {where}",
                "integrated from the thermal condition on the face (a film h (T - T_air), radiation, or the heat flow given), which is "
                f"exact for the solved temperatures; the recovered nodal flux would say {value_text(flow['recovered'], 'W')}")
    group = flow.get("error_faces") or []
    if flow.get("error") is None:
        doubt = "how far off it is cannot be told for this step"
    else:
        left = flow["expected"]  # round-off of an exact zero is not a heat flow
        left = "nothing" if abs(left) <= ROUND_OFF_SHARE * max(abs(flow["estimated"]), abs(flow["error"])) else value_text(left, "W")
        doubt = (f"over the {len(group)} faces" if len(group) > 1 else "on the one face") + (
            f" with no film, radiation or given heat flow of their own (face {listed(group, 12)}) that estimate adds up to "
            f"{value_text(flow['estimated'], 'W')} where the thermal conditions leave {left}: off by {value_text(flow['error'], 'W')}")
    part = "partly " if flow["source"] == "mixed" else ""
    return (f"about {size} leaves the part through {where}: {part}an estimate from the recovered nodal heat flux; {doubt}",
            "from recovered nodal fluxes, so approximate; it converges as the mesh is refined. A face held at a temperature has its heat "
            "exactly in field 'reaction_heat'")


class VolumeArgs(StepArgs):
    field: str | None = Field(None, description="Field to average and integrate over the volume. Leave it out for mass, volume and centre of mass only.")
    bodies: BodyIds | None = Field(None, description=BODIES_DOC)


class BodyMass(BaseModel):
    body: int
    material: str | None
    density: float | None = Field(description="kg/m^3")
    volume: float = Field(description="m^3")
    mass: float | None = Field(description="kg; null without a material.")
    centroid: list[float] | None = Field(description="Centre of the body, m.")


class VolumeOutput(BaseModel):
    result_id: str
    bodies: list[BodyMass]
    volume: float = Field(description="Volume of the chosen bodies in m^3.")
    mass: float | None = Field(description="Mass of the chosen bodies in kg; null when a material is missing.")
    centre_of_mass: list[float] | None = Field(description="Of the chosen bodies together, m, undeformed; null when a material is missing.")
    step: StepRef | None = Field(None, description="Step of the field; null when no field was asked for.")
    field: str | None = None
    label: str | None = None
    unit: str | None = Field(None, description="Unit of 'average'.")
    components: list[str] | None = None
    average: float | list[float | None] | None = Field(None, description="Volume-weighted average of the field in 'unit'.")
    integral: float | list[float | None] | None = Field(None, description="Integral of the field over the volume in integral_unit.")
    integral_unit: str | None = None
    notes: list[str]


@command("results.volume", summary="Mass, volume and centre of mass of bodies, and the average or integral of a field over them.",
         input=VolumeArgs, output=VolumeOutput, tags=("results",))
def volume(ctx: Context, args: VolumeArgs) -> VolumeOutput:
    """Mass uses the density in the study stored with the result. The integral of strain_energy_density is the strain
    energy in J. Lengths and volumes are those of the undeformed mesh, so a curved face is only as round as its elements."""
    import numpy as np

    from fea.results import query

    res = open_result(ctx.workspace, args.result_id)
    bodies = res.check_bodies(args.bodies)
    mesh = res.mesh
    chosen = bodies if bodies is not None else [int(b) for b in mesh.body_ids()]
    rows = []
    for b in chosen:
        m = res.materials.get(b)
        v = query.volume(mesh, bodies=[b])
        centroid = query.volume_integral(mesh, mesh.nodes, bodies=[b], location="node") / v
        rows.append(BodyMass(body=b, material=m.name if m else None, density=m.density if m else None, volume=v,
                             mass=m.density * v if m else None, centroid=js(centroid)))
    mass = sum(r.mass for r in rows) if all(r.mass is not None for r in rows) else None  # type: ignore[misc]
    centre = None if not mass else js(sum(r.mass * np.asarray(r.centroid) for r in rows) / mass)  # type: ignore[operator]
    out = VolumeOutput(result_id=res.result_id, bodies=rows, volume=sum(r.volume for r in rows), mass=mass, centre_of_mass=centre,
                       notes=[] if mass is not None else list(res.material_notes))
    if args.field is None:
        return out
    f = res.field(args.field, res.pick_step(args.step))
    if f.per_point:
        raise InputError(f"'{f.name}' holds several points per element, so it is not averaged here", code="not_a_scalar",
                         hint=f"use '{f.name.removesuffix('_ip')}', or results.sql on element_results after results.tables with include_ip true")
    if f.name.split(".")[0] in ("reaction_force", *NODAL_SUMS):
        raise InputError(f"'{f.name}' is a sum at each node, not a density, so it has no volume integral", code="not_a_density",
                         hint="results.face sums it over the supported faces")
    integral = query.volume_integral(mesh, f.values, bodies=bodies, location=f.location)
    out.step, out.field, out.label, out.unit, out.components = f.ref, f.name, f.label, f.unit, _components(f)
    out.integral, out.integral_unit = js(integral), unit_times_volume(f.unit)
    out.average = js(np.asarray(integral) / out.volume)
    out.notes += _field_notes(res, f)
    if None in (out.average if isinstance(out.average, list) else [out.average]):
        out.notes.append(f"the field is undefined at some {f.location}s of these bodies, so its average and integral are null")
    return out


# ---------------------------------------------------------------------------------------- export_vtu


class VtuOutput(BaseModel):
    result_id: str
    step: StepRef
    path: str = Field(description="The file, inside the workspace.")
    size_bytes: int
    arrays: dict[str, str] = Field(description="Stored field -> SI unit ('unknown' when the platform has no unit for it).")
    notes: list[str]


def _write_vtu(ctx: Context, res: OpenResult, pos: int) -> Path:
    """Write a step into the folder of exports. VTK does it, so in the engine service this runs in the render helper, like a picture."""
    from fea.viz.helper import run_picture

    folder = ctx.workspace.result_dir(res.result_id) / EXPORTS_DIR
    folder.mkdir(exist_ok=True)
    name = f"step_{pos:03d}.vtu"
    try:
        return Path(run_picture("export_vtu", ctx.workspace.root, res.result_id, pos, folder / name, timeout=EXPORT_TIMEOUT_S, check_cancelled=ctx.check_cancelled))
    except FeaError:
        for left in folder.glob(f".{name}.*"):  # half a file, when the helper was stopped while writing
            left.unlink(missing_ok=True)
        raise


@command("results.export_vtu", summary="Write one step as a .vtu file for ParaView and other VTK tools.",
         input=StepArgs, output=VtuOutput, read_only=False, destructive=False, idempotent=True, tags=("results",))
def export_vtu(ctx: Context, args: StepArgs) -> VtuOutput:
    """Holds the mesh, the body ids and the stored fields of the step in SI units; derived fields such as von Mises are
    not in it. ParaView also opens the result's own fields.vtkhdf directly, with every step; results.export_series writes
    every step as .vtu files."""
    from fea.core.results import FIELD_UNITS

    res = open_result(ctx.workspace, args.result_id)
    pos = res.pick_step(args.step)
    path = _write_vtu(ctx, res, pos)
    bare = res.bare_step(pos)
    notes = ["mode shapes have no physical amplitude"] if res.step_ref(pos).kind in ("mode", "buckling_mode") else []
    return VtuOutput(result_id=res.result_id, step=res.step_ref(pos), path=str(path), size_bytes=path.stat().st_size,
                     arrays={n: FIELD_UNITS.get(n, "unknown") for n in [*bare.node_fields, *bare.elem_fields]}, notes=notes)


# ------------------------------------------------------------------------------------- export_series


class SeriesArgs(ResultArgs):
    steps: list[int] | None = Field(None, min_length=1, description=(
        "Step numbers to write, as in results.info; they are written in their stored order. Default: every step."))


class SeriesOutput(BaseModel):
    result_id: str
    path: str = Field(description="The .pvd index, inside the workspace. Open this one in ParaView: it lists the files of all steps.")
    files: list[str] = Field(description="The .vtu files beside it, one per step.")
    steps: list[int] = Field(description="The step of each file.")
    times: list[float] = Field(description="What ParaView's time shows for each file.")
    time_meaning: str = Field(description="What those numbers are: the time in s, the load factor, or the step number.")
    total_bytes: int
    notes: list[str]


#: Step kinds whose value can stand as ParaView's time, and what it is.
_SERIES_TIME = {"time": "time in s", "increment": "load factor"}


def _series_times(refs: list[StepRef]) -> tuple[list[float], str]:
    """The time of each step for the index: its own value where the steps follow each other, else the step number."""
    kinds, values = {r.kind for r in refs}, [r.value for r in refs]
    if len(kinds) == 1 and (meaning := _SERIES_TIME.get(refs[0].kind)) and None not in values:
        if all(b > a for a, b in zip(values, values[1:], strict=False)):
            return [float(v) for v in values], meaning
    return [float(r.step) for r in refs], "step number"


@command("results.export_series", summary="Write every step as a .vtu file with one .pvd index, which ParaView opens as a series.",
         input=SeriesArgs, output=SeriesOutput, long_running=True, read_only=False, destructive=False, idempotent=True, tags=("results",))
def export_series(ctx: Context, args: SeriesArgs) -> SeriesOutput:
    """For tools that cannot read the result's own fields.vtkhdf, which holds every step already. The files hold
    what results.export_vtu writes: the stored fields in SI units, no derived ones. A cancelled job leaves no new file."""
    from fea.results.store import write_pvd

    res = open_result(ctx.workspace, args.result_id)
    chosen = sorted({res.pick_step(k) for k in args.steps}) if args.steps is not None else list(range(res.n_steps))
    if not chosen:
        res.pick_step(None)  # says that there is no step
    folder = ctx.workspace.result_dir(res.result_id) / EXPORTS_DIR
    before = set(folder.glob("*.vtu"))
    files: list[Path] = []
    try:
        for i, pos in enumerate(chosen):
            ctx.check_cancelled()
            ctx.progress(i / len(chosen), f"writing step {pos}, {i + 1} of {len(chosen)}")
            files.append(_write_vtu(ctx, res, pos))
        ctx.check_cancelled()
    except FeaError:
        for new in set(files) - before:
            new.unlink(missing_ok=True)
        raise
    refs = [res.step_ref(k) for k in chosen]
    times, meaning = _series_times(refs)
    index = write_pvd(folder / "steps.pvd", [(t, f.name) for t, f in zip(times, files, strict=True)])  # last, so it never names a missing file
    ctx.progress(1.0, "series written")
    notes = [f"ParaView's time is the {meaning}"]
    if any(r.kind in ("mode", "buckling_mode") for r in refs):
        notes.append("mode shapes have no physical amplitude")
    return SeriesOutput(result_id=res.result_id, path=str(index), files=[str(f) for f in files], steps=chosen, times=times, time_meaning=meaning,
                        total_bytes=index.stat().st_size + sum(f.stat().st_size for f in files), notes=notes)


# --------------------------------------------------------------------------------------------- tables


class TablesArgs(ResultArgs):
    rebuild: bool = Field(False, description="Write the tables again even when they exist. Results never change, so this is rarely needed.")
    float32: bool = Field(False, description="Store field values with about 7 digits instead of 16; about half the size.")
    include_ip: bool = Field(False, description=(
        "Also write the integration-point fields (stress_ip, strain_ip, plastic_strain_ip) into element_results: 24 columns for each "
        "tensor, which can double the size or more."))


class TableColumn(BaseModel):
    column: str = Field(description="Name to use in SQL, e.g. stress_von_mises.")
    unit: str = Field(description="SI unit; '1' is dimensionless, '' for ids and text.")


class TablesOutput(BaseModel):
    result_id: str
    directory: str = Field(description="Folder with one Parquet file per table, inside the workspace.")
    created: bool = Field(description="False: the tables were there already and were kept.")
    tables: dict[str, list[TableColumn]] = Field(description="Table name -> its columns, for results.sql.")
    files: dict[str, int] = Field(description="File name -> size in bytes.")
    total_bytes: int
    seconds: float | None = Field(description="Time the export took, s; null when it was not run.")
    notes: list[str]


def _tables_dir(res: OpenResult) -> Path:
    return res.ws.result_dir(res.result_id) / TABLES_DIR


@command("results.tables", summary="Write a result as Parquet tables, one row per node and step, so results.sql can query it.",
         input=TablesArgs, output=TablesOutput, long_running=True, read_only=False, tags=("results",))
def tables(ctx: Context, args: TablesArgs) -> TablesOutput:
    """A job: some 5 to 20 s for half a million nodes and 3 steps. Run it once per result before results.sql. Tables that exist are
    kept. The files also open in pandas, Polars, DuckDB and most data tools."""
    from fea.results.tables import write_tables

    res = open_result(ctx.workspace, args.result_id)
    final = _tables_dir(res)
    if (final / TABLES_MANIFEST).is_file() and not args.rebuild and (not args.include_ip or _tables_manifest(final).get("include_ip")):
        ctx.progress(1.0, "the tables exist already")
        return _tables_output(res, created=False, seconds=None)
    for left in final.parent.glob(f".{TABLES_DIR}.*.partial"):
        if time.time() - left.stat().st_mtime > TABLES_ABANDONED_S:
            shutil.rmtree(left, ignore_errors=True)
    ctx.progress(0.0, "reading the mesh")
    reads = res.n_steps * (2 if res.info["fields"]["elem_fields"] else 1)  # node fields of every step, then element fields
    done = 0

    def on_step(pos: int) -> None:
        nonlocal done
        ctx.check_cancelled()
        ctx.progress(0.1 + 0.85 * min(done / max(reads, 1), 1.0), f"working on step {pos + 1} of {res.n_steps}")
        done += 1

    result = res.lazy_result(on_step)
    # written next to the final folder and swapped in when complete, so a cancelled job leaves nothing half done
    partial = final.with_name(f".{TABLES_DIR}.{uuid.uuid4().hex[:8]}.partial")
    try:
        ctx.check_cancelled()
        ctx.progress(0.05, "writing the mesh tables")
        stats = write_tables(result, res.mesh, partial, materials=res.strength_materials, float32=args.float32, include_ip=args.include_ip,
                             cancel=ctx.check_cancelled)
        ctx.check_cancelled()
        _swap_in(partial, final)
    finally:
        shutil.rmtree(partial, ignore_errors=True)
    ctx.progress(1.0, "tables written")
    return _tables_output(res, created=True, seconds=stats["seconds"])


def _swap_in(partial: Path, final: Path) -> None:
    old = final.with_name(f".{TABLES_DIR}.{uuid.uuid4().hex[:8]}.partial") if final.exists() else None
    try:
        if old is not None:
            final.rename(old)
        partial.rename(final)
    except PermissionError as exc:
        if old is not None and old.exists() and not final.exists():
            old.rename(final)
        raise FeaError("the result's tables are in use and cannot be replaced", code="result_busy",
                       hint="close the programs that read them, then retry") from exc
    if old is not None:
        shutil.rmtree(old, ignore_errors=True)


def _tables_output(res: OpenResult, *, created: bool, seconds: float | None) -> TablesOutput:
    folder = _tables_dir(res)
    files = {p.name: p.stat().st_size for p in sorted(folder.glob("*.parquet"))}
    notes = ["'step' in the tables is the step number the other commands take",
             "for mode and buckling steps the fields are relative: they have no physical amplitude"]
    if not (folder / "element_results.parquet").is_file():
        notes.append("no table element_results: this result has no element field to put in it")
    manifest = _tables_manifest(folder)
    notes += [f"not in the tables: {_left_out(x)}" for x in manifest.get("not_tabulated", [])]
    if manifest.get("nan_as_null"):
        notes.append(f"NULL where the field is undefined (NaN), so max, sum and avg skip those rows: {listed(_null_columns(manifest['nan_as_null']), 10)}")
    return TablesOutput(result_id=res.result_id, directory=str(folder), created=created, tables=_table_columns(folder), files=files,
                        total_bytes=sum(files.values()), seconds=seconds, notes=notes + res.material_notes)


def _table_columns(folder: Path) -> dict[str, list[TableColumn]]:
    import pyarrow.parquet as pq

    units = _column_units(folder)
    return {p.stem: [TableColumn(column=c, unit=units.get(c, "")) for c in pq.read_schema(p).names] for p in sorted(folder.glob("*.parquet"))}


def _tables_manifest(folder: Path) -> dict[str, Any]:
    return json.loads((folder / TABLES_MANIFEST).read_text(encoding="utf-8"))


def _null_columns(record: list[dict[str, Any]]) -> list[str]:
    return [f"{r['column']} ({sum(r['rows'])} rows on step {int_ranges(r['steps'])})" for r in record]


def _left_out(item: Any) -> str:
    return f"{item['field']} ({item['reason']})" if isinstance(item, dict) and {"field", "reason"} <= item.keys() else str(item)


def _column_units(folder: Path) -> dict[str, str]:
    manifest = _tables_manifest(folder)
    return {c: v.get("unit") or "" for c, v in {**manifest.get("element_columns", {}), **manifest["columns"]}.items()}


# ------------------------------------------------------------------------------------------------ sql


class SqlArgs(ResultArgs):
    sql: str = Field(min_length=1, max_length=20_000, description=(
        "One SELECT (or WITH ... SELECT) statement in DuckDB SQL. Tables: nodes(node, x, y, z), node_faces(node, face), "
        "node_bodies(node, body), elements(element, body, n0..n9), faces(face, area, n_tris, n_nodes), "
        "steps(step, position, kind, value, value_unit, label, meta), node_results(step, node, <field columns>), "
        "element_results(step, element, stress_error, ...). A field column is the field name with '.' written '_', e.g. stress_von_mises. "
        "All values are SI. results.tables lists every column with its unit."))
    max_rows: int = Field(SQL_DEFAULT_ROWS, ge=1, le=SQL_MAX_ROWS, description="Most rows to return. Aggregate in SQL instead: some 400 rows of 6 numbers are already too long for a client that reads text.")


class SqlColumn(BaseModel):
    name: str
    type: str = Field(description="DuckDB type.")
    unit: str | None = Field(description="SI unit when the column is a table column under its own name; null for expressions and renamed columns.")


class SqlOutput(BaseModel):
    result_id: str
    columns: list[SqlColumn]
    rows: list[list[Any]] = Field(description="Values in column order. null is SQL NULL, NaN or infinity (undefined).")
    n_rows: int = Field(description="Rows returned here.")
    truncated: bool = Field(description="True: the query has more rows than max_rows and the rest were left out.")
    seconds: float
    notes: list[str]


@command("results.sql", summary="Answer a question about a result with one read-only SQL query on its tables.",
         input=SqlArgs, output=SqlOutput, tags=("results",))
def sql(ctx: Context, args: SqlArgs) -> SqlOutput:
    """Needs the tables from results.tables. Only one SELECT or WITH statement is accepted; the connection cannot read other
    files, write anything or reach the network. Example, the ten highest stresses on face 5:
    SELECT n.node, x, y, z, stress_von_mises FROM node_results r JOIN nodes n USING (node) JOIN node_faces f USING (node)
    WHERE step = 0 AND face = 5 ORDER BY stress_von_mises DESC LIMIT 10."""
    import duckdb

    res = open_result(ctx.workspace, args.result_id)
    folder = _tables_dir(res)
    if not (folder / TABLES_MANIFEST).is_file():
        raise NotFoundError(f"result '{res.result_id}' has no tables yet", code="no_tables",
                            hint=f"run results.tables with result_id '{res.result_id}' first; it is a job")
    _check_select(args.sql)
    con = _locked_connection(folder)
    timer = threading.Timer(SQL_TIMEOUT_S, con.interrupt)
    t0 = time.perf_counter()
    try:
        timer.start()
        cursor = con.execute(args.sql)
        raw = cursor.fetchmany(args.max_rows + 1)
        described = [(d[0], str(d[1])) for d in cursor.description or []]
    except duckdb.InterruptException as exc:
        raise InputError(f"the query ran longer than {SQL_TIMEOUT_S:g} s and was stopped", code="sql_timeout",
                         hint="filter by step and node first, or join on fewer rows") from exc
    except duckdb.PermissionException as exc:
        raise InputError("the query tries to read or write outside the result's tables", code="sql_not_allowed",
                         hint=f"only these tables can be read: {', '.join(p.stem for p in sorted(folder.glob('*.parquet')))}") from exc
    except duckdb.Error as exc:
        raise InputError(f"the query failed: {_first_lines(str(exc))}", code="sql_error", hint=_sql_hint(folder)) from exc
    finally:
        timer.cancel()
        con.close()
    units = _column_units(folder)
    notes = []
    if _tables_manifest(folder).get("steps") != list(range(res.n_steps)):
        notes.append("these tables were not written by results.tables: 'step' is the solver's index, and steps.position is the number other commands take")
    truncated = len(raw) > args.max_rows
    if truncated:
        notes.append(f"only the first {args.max_rows} rows are returned (max_rows; the limit is {SQL_MAX_ROWS})")
    rows = [[_sql_value(v) for v in row] for row in raw[: args.max_rows]]
    return SqlOutput(result_id=res.result_id, columns=[SqlColumn(name=n, type=t, unit=units.get(n) or None) for n, t in described],
                     rows=rows, n_rows=len(rows), truncated=truncated, seconds=time.perf_counter() - t0, notes=notes)


#: Comments, white space and opening brackets that may stand before the first word of a statement.
_SQL_START = re.compile(r"(?:\s+|--[^\n]*(?:\n|$)|/\*.*?\*/|\()*([A-Za-z]*)", re.DOTALL)
_SQL_RULE = "write one SELECT statement, or WITH ... SELECT"
#: Applied after the tables are registered. Without external access DuckDB opens no file, extension or address at all
#: (the tables are read by Arrow); the last line stops a query from changing any of this back.
_SQL_LOCKDOWN = (
    "SET python_enable_replacements=false",
    "SET autoinstall_known_extensions=false",
    "SET autoload_known_extensions=false",
    "SET temp_directory=''",
    f"SET memory_limit='{SQL_MEMORY_LIMIT}'",
    f"SET threads={SQL_THREADS}",
    "SET enable_external_access=false",
    "SET lock_configuration=true",
    "BEGIN TRANSACTION READ ONLY",
)


def _check_select(text: str) -> None:
    """Refuse anything that is not exactly one SELECT or WITH ... SELECT, with a message that says what it is."""
    import duckdb

    try:
        statements = duckdb.extract_statements(text)
    except duckdb.Error as exc:
        raise InputError(f"the SQL could not be read: {_first_lines(str(exc))}", code="sql_error", hint=_SQL_RULE) from exc
    if len(statements) != 1:
        raise InputError(f"expected one SQL statement, got {len(statements)}", code="sql_not_allowed", hint=_SQL_RULE)
    first = _SQL_START.match(text).group(1).upper()  # type: ignore[union-attr]
    if statements[0].type != duckdb.StatementType.SELECT or first not in ("SELECT", "WITH"):
        raise InputError(f"only queries are allowed, not {first or 'this statement'}", code="sql_not_allowed", hint=_SQL_RULE)
    # a WITH clause can hold a COPY, INSERT, UPDATE or DELETE, and the statement still counts as a SELECT
    with duckdb.connect(":memory:") as con:
        tree = json.loads(con.execute("SELECT json_serialize_sql(?::VARCHAR)", [text]).fetchone()[0])  # type: ignore[index]
    writes = sorted(_writing_nodes(tree))
    if writes:
        raise InputError(f"only queries are allowed, but a WITH clause holds {', '.join(writes)}", code="sql_not_allowed", hint=_SQL_RULE)


def _writing_nodes(tree: Any) -> set[str]:
    """Kinds of data-changing statements inside a parsed query (their node types end in ``_QUERY_NODE``)."""
    found: set[str] = set()
    stack = [tree]
    while stack:
        item = stack.pop()
        if isinstance(item, dict):
            kind = item.get("type")
            if isinstance(kind, str) and kind.endswith("_QUERY_NODE"):
                found.add(kind.removesuffix("_QUERY_NODE"))
            stack.extend(item.values())
        elif isinstance(item, list):
            stack.extend(item)
    return found


def _locked_connection(folder: Path):
    """An in-memory DuckDB connection that sees only this result's tables and cannot touch a file or the network."""
    import duckdb
    import pyarrow.dataset as ds

    con = duckdb.connect(":memory:")
    try:
        for path in sorted(folder.glob("*.parquet")):
            con.register(path.stem, ds.dataset(path, format="parquet"))
        for statement in _SQL_LOCKDOWN:
            con.execute(statement)
    except BaseException:
        con.close()
        raise
    return con


def _sql_hint(folder: Path) -> str:
    return "tables: " + "; ".join(f"{t}({', '.join(c.column for c in cols)})" for t, cols in _table_columns(folder).items())


def _first_lines(message: str, n: int = 2) -> str:
    return " ".join(line.strip() for line in message.strip().splitlines()[:n] if line.strip())


def _sql_value(v: Any) -> Any:
    """A DuckDB value as JSON: decimals as numbers, NaN and infinity as null, dates and blobs as text."""
    from decimal import Decimal

    if isinstance(v, Decimal):
        v = float(v)
    if v is None or isinstance(v, (bool, int, str)):
        return v
    if isinstance(v, (float, list, tuple, dict)):
        return js([_sql_value(x) for x in v]) if isinstance(v, (list, tuple)) else (
            {str(k): _sql_value(x) for k, x in v.items()} if isinstance(v, dict) else js(v))
    return str(v)


# --------------------------------------------------------------------------------------------- delete


class DeleteOutput(BaseModel):
    result_id: str
    deleted: bool
    freed_bytes: int = Field(description="Size of the removed files, pictures and tables included.")


@command("results.delete", summary="Permanently delete one stored result with its pictures, tables and exports.",
         input=ResultArgs, output=DeleteOutput, read_only=False, tags=("results",))
def delete(ctx: Context, args: ResultArgs) -> DeleteOutput:
    """There is no undo; the study can be run again. The mesh and the study it came from stay. Fails with code
    'result_busy' while another program has one of the files open."""
    from fea.results import store

    res = open_result(ctx.workspace, args.result_id)
    freed = sum(p.stat().st_size for p in ctx.workspace.result_dir(res.result_id).rglob("*") if p.is_file())
    forget_mesh(ctx.workspace, res.result_id)
    store.delete_result(ctx.workspace, res.result_id)
    log.info("deleted result %s (%d bytes)", res.result_id, freed)
    return DeleteOutput(result_id=res.result_id, deleted=True, freed_bytes=freed)
