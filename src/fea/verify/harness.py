"""The verification harness: run benchmark cases through the engines and say how far each target is from its reference.

``run_case`` builds a case's geometry, meshes it at each refinement level, solves it with every variant asked
for (the in-house engines under one or more integration presets, and CalculiX), reads each target out of each
result and compares it with the reference and tolerance read at run time (``verify/targets.yaml``, else the
case module). ``run_all`` does that for many cases and writes a JSON and a Markdown report.

The rules that keep the report honest:

* a target outside its fail band is a miss, whatever the cause;
* a solve that did not happen is "not run" with the reason: the runner refused the study, the runner is
  missing, the solve raised an error, the mesh is over the node budget, or a case extension could not be
  applied (``fea.verify.harness_extensions``). A case is never solved without its extensions;
* nothing in a case or a solver setting is changed to move a number. The harness sets only the integration
  preset and the thread count, and the device when the caller forces one, and says so in the report;
* a stored result stands for a solve only when everything it was made with is unchanged
  (``fea.verify.harness_reuse``); otherwise the case is solved again and the report says why;
* manufactured solutions (``fea.verify.harness_manufactured``), when asked for, stand beside the targets and are not
  counted among them; a run that read no target says so in its first note;
* the report holds no path of the machine it was made on (``fea.verify.harness_report.portable``);
* the runners are called directly. They do not run the study preflight, so setups it would flag by design
  (free-free bodies, loads on supported faces) are solved as the case defines them.

Wall times are those of this run on whatever else the machine was doing; they are indicative only.
"""

from __future__ import annotations

import logging
import os
import platform
import time
import uuid
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np

from fea.core.errors import FeaError, InputError, JobCancelled, NotSupportedError
from fea.core.results import ResultSet
from fea.core.study import StudyType
from fea.verify.harness_extensions import NotRun, describe, has_extensions, prepare_inhouse, run_ccx_extended
from fea.verify.harness_extract import (
    SHAPE_STEP_KINDS,
    ResultView,
    evaluate,
    evaluation_order,
    judge,
    mode_frequencies,
    with_waiting_targets,
)
from fea.verify.harness_model import (
    CaseReport,
    ConvergenceRecord,
    Counts,
    ManufacturedRecord,
    MeshRecord,
    Miss,
    ParityRecord,
    RunRecord,
    Summary,
    TargetInfo,
    TargetResult,
    VerificationReport,
    nothing_read,
    num,
    summarize,
)
from fea.verify.harness_reuse import UNKNOWN, fingerprint, read_stored, source_state

log = logging.getLogger(__name__)

__all__ = [
    "BACKENDS", "DEFAULT_INTEGRATION", "DEFAULT_MAX_NODES", "LEVELS", "CaseReport", "ConvergenceRecord", "Counts",
    "MeshRecord", "Miss", "ParityRecord", "RunRecord", "Summary", "TargetInfo", "TargetResult",
    "VerificationReport", "current_targets", "load_report", "run_all", "run_case", "select_cases",
]

#: Mesh levels, coarse to fine. Every case gives one element size per level.
LEVELS: tuple[str, ...] = ("coarse", "medium", "fine")
BACKENDS: tuple[str, ...] = ("inhouse", "ccx")
#: In-house integration presets run by default: CalculiX's own rules (for same-mesh parity) and the engine default.
DEFAULT_INTEGRATION: tuple[str, ...] = ("calculix", "standard")
#: A mesh with more nodes than this is not solved; the level is reported as not run. The owner's to change.
DEFAULT_MAX_NODES = 300_000
#: Longest one solve may take, in seconds. CalculiX is ended at the limit. An in-house solve is asked to stop: it
#: looks between its stages, iterations and time steps, so a single factorization is finished first.
DEFAULT_SOLVE_TIMEOUT_S = 3600.0
#: Longest one mesh may take, in seconds.
MESH_TIMEOUT_S = 1800.0
#: Two levels count as different meshes for a convergence order when their sizes differ by at least this ratio.
MIN_REFINEMENT_RATIO = 1.1
#: An error below this fraction of the reference (or of the value) is round-off: no order is fitted through it.
ROUNDOFF_FRACTION = 1e-9
#: Two converged states are at the same load factor when their values differ by less than this fraction.
SAME_LOAD_FACTOR = 1e-9
#: Matrices whose integration rule matters to each study type (for the note on presets that coincide).
MATRICES_BY_STUDY = {
    "static": ("stiffness",),
    "buckling": ("stiffness", "geometric"),
    "modal": ("stiffness", "mass"),
    "thermal": ("conductivity",),
    "thermal_stress": ("stiffness", "conductivity"),
    "nonlinear_static": ("stiffness", "geometric"),
}
#: Study types whose loads the in-house engine integrates the same way under every preset.
ONE_LOAD_RULE = ("modal",)
#: Which convergence rate a target is expected to show on smooth problems (keys of TET10_EXPECTED_ORDER).
RATE_BY_FIELD = {"displacement": "l2", "temperature": "l2", "stress": "energy", "strain": "energy",
                 "heat_flux": "energy", "von_mises": "energy", "plastic_strain": "energy"}
RATE_BY_KIND = {"mode_frequency": "eigenvalue", "buckling_factor": "eigenvalue"}
#: Extraction kinds with no mesh convergence to measure.
NO_CONVERGENCE_KINDS = ("rigid_mode_count",)
#: Characters kept of an error message or a failed check in the report.
MESSAGE_LIMIT = 400
#: What limits the agreement of the two engines, said once in the report.
PARITY_FLOOR_NOTE = (
    "In-house against CalculiX: CalculiX's nodal stress is its own extrapolation from the integration points, read "
    "from its .frd file (six digits), so stress cannot agree better than about 1e-5; cases that need a harness-written "
    "deck read every CalculiX field from the .frd file, so nothing there agrees better than about 1e-6.")
#: Result fields compared between the in-house and the CalculiX result, with the target fields read from each.
PARITY_FIELDS = {"displacement": ("displacement",), "stress": ("stress", "von_mises"), "temperature": ("temperature",)}

Runner = Callable[..., ResultSet]


# ------------------------------------------------------------------------------------------ options
@dataclass
class _Options:
    workdir: Path
    backends: tuple[str, ...]
    levels: tuple[str, ...]
    integration: tuple[str, ...]
    threads: int
    max_nodes: int
    timeout: float | None
    runners: dict[str, Runner]
    custom: frozenset[str]  # backends whose runner was supplied by the caller
    keep_files: bool
    device: str | None
    progress: Callable[[float | None, str], None] | None
    cancel: Any
    targets_yaml: dict[str, Any] | None
    targets_source: str
    store: str = "workspace"  # folder under ``workdir`` that keeps imported geometry and meshes

    def variants(self) -> list[_Variant]:
        out: list[_Variant] = []
        if "inhouse" in self.backends:
            out += [_Variant(f"inhouse:{p}", "inhouse", p) for p in self.integration]
        if "ccx" in self.backends:
            out.append(_Variant("ccx", "ccx", None))
        for name in self.backends:
            if name not in ("inhouse", "ccx"):
                out.append(_Variant(name, name, None))
        return out


@dataclass(frozen=True)
class _Variant:
    name: str
    backend: str
    integration: str | None


class _SolveLimit:
    """The ``cancel`` of one in-house solve: the caller's own, and the time limit. ``passed`` tells the two apart."""

    def __init__(self, seconds: float | None, cancel: Any):
        self.seconds, self.cancel = seconds, cancel
        self.started = time.perf_counter()
        self.passed = False

    def __call__(self) -> bool:
        _check_cancel(self.cancel)
        self.passed = self.seconds is not None and time.perf_counter() - self.started > self.seconds
        return self.passed


@dataclass
class _Solved:
    result: ResultSet
    view: ResultView
    values: dict[str, float | None] = field(default_factory=dict)


def _inhouse_runner(mesh, study, materials, *, workdir, threads, timeout, cancel, progress, keep_files, **extra):
    from fea.studies.run import run_study

    return run_study(mesh, study, materials, backend="inhouse", workdir=workdir, progress=progress, cancel=cancel,
                     confidence=False, **extra)


def _ccx_runner(mesh, study, materials, *, workdir, threads, timeout, cancel, progress, keep_files, **extra):
    from fea.ccx.solve import run_ccx_study

    return run_ccx_study(mesh, study, materials, workdir=workdir, jobname="job", threads=threads, timeout=timeout,
                         cancel=cancel, progress=progress, keep_files=keep_files)


DEFAULT_RUNNERS: dict[str, Runner] = {"inhouse": _inhouse_runner, "ccx": _ccx_runner}


def _tuple(value: Any, default: tuple[str, ...]) -> tuple[str, ...]:
    if value is None:
        return default
    return (value,) if isinstance(value, str) else tuple(value)


def _options(*, workdir, backends, levels, integration, threads, max_nodes, timeout, runners, keep_files, device,
             progress, cancel) -> _Options:
    from fea.core.config import settings
    from fea.fem.shape import INTEGRATION_RULES

    levels = _tuple(levels, LEVELS)
    bad = [name for name in levels if name not in LEVELS]
    if bad:
        raise InputError(f"unknown mesh level(s) {bad}", code="unknown_level", hint=f"use {', '.join(LEVELS)}")
    integration = _tuple(integration, DEFAULT_INTEGRATION)
    bad = [name for name in integration if name not in INTEGRATION_RULES]
    if bad:
        raise InputError(f"unknown integration preset(s) {bad}", code="unknown_integration",
                         hint=f"use {', '.join(INTEGRATION_RULES)}")
    backends = _tuple(backends, BACKENDS)
    table = {**DEFAULT_RUNNERS, **(runners or {})}
    bad = [name for name in backends if name not in table]
    if bad:
        raise InputError(f"unknown backend(s) {bad}", code="unknown_backend", hint=f"use {', '.join(table)}")
    yaml_targets, source = _yaml_targets()
    return _Options(
        workdir=Path(workdir).absolute(), backends=backends, levels=tuple(sorted(set(levels), key=LEVELS.index)),
        integration=integration, threads=int(threads) if threads else int(settings().cpu_threads),
        max_nodes=int(max_nodes), timeout=timeout, runners=table, custom=frozenset(runners or {}),
        keep_files=keep_files, device=device, progress=progress, cancel=cancel, targets_yaml=yaml_targets,
        targets_source=source,
    )


def _yaml_targets() -> tuple[dict[str, Any] | None, str]:
    """The targets file read now, or None with the reason when it cannot be read."""
    from fea.verify.cases.targets_io import default_path, load_targets_yaml

    path = default_path()
    try:
        return load_targets_yaml(), f"{path.parent.name}/{path.name}"
    except (FeaError, OSError, ValueError) as exc:
        log.warning("the targets file could not be read (%s); using the case modules", exc)
        return None, f"case modules (the targets file could not be read: {exc})"


def _check_cancel(cancel: Any) -> None:
    if cancel is None:
        return
    hit = cancel.is_set() if hasattr(cancel, "is_set") else cancel()
    if hit:
        raise JobCancelled("the verification run was cancelled")


def _short(text: Any) -> str:
    line = " ".join(str(text).split())
    return line if len(line) <= MESSAGE_LIMIT else line[: MESSAGE_LIMIT - 3] + "..."


# ------------------------------------------------------------------------------------------ targets
def _band_text(target: Any) -> str:
    parts = []
    for tol in target.tolerances:
        size = []
        if tol.relative is not None:
            size.append(f"{100.0 * tol.relative:g} %")
        if tol.absolute is not None:
            size.append(f"{tol.absolute:.3g} {target.unit}")
        parts.append(f"{tol.kind} {' or '.join(size)}")
    return ", ".join(parts)


def _targets(case: Any, opts: _Options) -> tuple[list[Any], str, list[str]]:
    """The case's targets as the targets file states them now; the case module's own where the file has none."""
    if opts.targets_yaml is None:
        return list(case.targets), opts.targets_source, []
    out, notes = [], []
    for t in case.targets:
        listed = opts.targets_yaml.get(f"{case.id}.{t.name}")
        if listed is None:
            notes.append(f"target '{t.name}' is not in the targets file: the case module's value is used")
            out.append(t)
            continue
        if listed.value != t.value or listed.tolerances != t.tolerances or listed.extraction != t.extraction:
            notes.append(f"target '{t.name}': the targets file ({listed.value:.9g}) and the case module ({t.value:.9g}) "
                         "differ in value, tolerance or extraction; the targets file is used")
        out.append(listed)
    return out, opts.targets_source, notes


def current_targets(case: Any) -> tuple[list[TargetInfo], str, list[str]]:
    """A case's targets as a run would read them now: the records, where they come from, and any notes."""
    yaml_targets, source = _yaml_targets()
    if yaml_targets is None:
        return [_info(t) for t in case.targets], source, []
    notes, out = [], []
    for t in case.targets:
        listed = yaml_targets.get(f"{case.id}.{t.name}")
        if listed is None:
            notes.append(f"target '{t.name}' is not in the targets file: the case module's value is used")
        out.append(_info(listed or t))
    return out, source, notes


def _info(target: Any) -> TargetInfo:
    j = judge(None, target)
    return TargetInfo(name=target.name, quantity=target.quantity, unit=target.unit, reference=float(target.value),
                      fail_band=num(j.fail_band), warn_band=num(j.warn_band), tolerance=_band_text(target),
                      status=target.status, basis=target.basis, extraction=target.extraction.kind,
                      citation=target.citation.text())


# ----------------------------------------------------------------------------------------- one case
@dataclass
class _Geometry:
    model: Any
    faces: Callable[[Any], list[int]]
    bodies: Callable[[Any], list[int]]
    workspace: Any

    def face_ids(self, names: Sequence[str]) -> list[int]:
        from fea.core.geometry import FacesByName

        return self.faces(FacesByName(names=list(names)))


def _geometry(case: Any, opts: _Options) -> _Geometry:
    from fea.core.workspace import Workspace
    from fea.geometry.select import resolver_for
    from fea.geometry.store import import_step

    workspace = Workspace(opts.workdir / opts.store).ensure()
    step = case.build_geometry(opts.workdir / "step" / case.id)
    model = import_step(step, workspace, name=case.id)
    if not model.gate.passed:
        failed = [c.message for c in model.gate.checks if c.severity == "fail" and not c.passed]
        raise NotRun("the geometry did not pass the import gate: " + "; ".join(failed), code="geometry_gate")
    faces, bodies = resolver_for(model)
    return _Geometry(model=model, faces=faces, bodies=bodies, workspace=workspace)


def _materials(study: Any, mesh: Any) -> dict[int, Any]:
    from fea.core.materials import get_material

    bodies = [int(b) for b in mesh.body_ids()]
    table: dict[int, Any] = {}
    for assignment in study.materials:
        ids = bodies if assignment.bodies.by == "all" else [int(i) for i in assignment.bodies.ids]
        for b in ids:
            if b in bodies:
                table[b] = get_material(assignment.material)
    missing = [b for b in bodies if b not in table]
    if missing:
        raise NotRun(f"body(ies) {missing} of the mesh have no material in the case's study", code="material_missing")
    return table


def _mesh(case: Any, level: str, geo: _Geometry, opts: _Options, seen: dict[str, str]) -> tuple[MeshRecord, Any, Any]:
    """Mesh one level. Returns the record, the mesh (None when it cannot be used) and the resolved study."""
    from fea.core.study import resolve_study
    from fea.mesh.generate import generate_mesh
    from fea.verify.convergence import characteristic_size

    index = LEVELS.index(level)
    record = MeshRecord(level=level, status="failed", size=num(case.mesh.sizes[index]))
    started = time.perf_counter()
    try:
        study = resolve_study(case.study_for(level), geo.faces, geo.bodies)
        mesh = generate_mesh(geo.model, study.mesh, workspace=geo.workspace, timeout=MESH_TIMEOUT_S, cancel=opts.cancel)
    except JobCancelled:
        raise
    except FeaError as exc:
        record.reason = _short(f"{exc.code}: {exc.message}")
        record.seconds = time.perf_counter() - started
        return record, None, None
    record.seconds = time.perf_counter() - started
    record.n_nodes, record.n_elements = int(mesh.n_nodes), int(mesh.n_tets)
    try:
        record.h = num(characteristic_size(mesh))  # integrates every element: an inverted one raises here
    except FeaError as exc:
        record.reason = _short(f"the mesh cannot be used: {exc.code}: {exc.message}")
        return record, None, None
    record.mesh_id = mesh.meta.get("mesh_id")
    record.content_hash = mesh.content_hash()[:16]
    record.warnings = [_short(w) for w in mesh.meta.get("warnings") or []]
    record.same_mesh_as = seen.get(record.content_hash)
    seen.setdefault(record.content_hash, level)
    if mesh.n_nodes > opts.max_nodes:
        record.status = "over_budget"
        record.reason = (f"the mesh has {mesh.n_nodes} nodes, above the harness budget of {opts.max_nodes} "
                         "(max_nodes); it was not solved")
        return record, None, study
    record.status = "meshed"
    return record, mesh, study


def _not_run(report: CaseReport, targets: Sequence[Any], level: str, variant: _Variant, status: str, reason: str,
             code: str | None = None, mesh: MeshRecord | None = None) -> None:
    report.runs.append(RunRecord(level=level, variant=variant.name, backend=variant.backend,
                                 integration=variant.integration, status=status, reason=_short(reason), code=code,
                                 n_nodes=mesh.n_nodes if mesh else None, n_elements=mesh.n_elements if mesh else None))
    for t in targets:
        j = judge(None, t)
        report.results.append(TargetResult(target=t.name, level=level, variant=variant.name, reference=float(t.value),
                                           fail_band=num(j.fail_band), warn_band=num(j.warn_band), verdict=j.verdict,
                                           reason=_short(f"{status}: {reason}"), n_nodes=mesh.n_nodes if mesh else None))


def _with_solver(study: Any, variant: _Variant, opts: _Options) -> Any:
    update: dict[str, Any] = {"threads": opts.threads}
    if variant.integration is not None:
        update["integration"] = variant.integration
    if opts.device is not None:
        update["device"] = opts.device
    return study.model_copy(update={"solver": study.solver.model_copy(update=update)})


def _call_runner(case: Any, variant: _Variant, mesh: Any, study: Any, materials: dict[int, Any], geo: _Geometry,
                 opts: _Options, run_dir: Path, limit: _SolveLimit) -> tuple[ResultSet, list[str]]:
    """Solve one variant, with the case's extensions applied and confirmed. Raises ``NotRun`` or the runner's error."""
    cancel = limit if variant.backend == "inhouse" else opts.cancel  # CalculiX is ended by its own ``timeout``
    common = {"workdir": run_dir, "threads": opts.threads, "timeout": opts.timeout, "cancel": cancel,
              "progress": None, "keep_files": opts.keep_files}
    runner = opts.runners[variant.backend]
    if not has_extensions(case):
        extra = {"geometry": geo.model} if study.type.value == "electronics_cooling" else {}
        return runner(mesh, study, materials, **common, **extra), []
    if variant.backend == "ccx" and "ccx" not in opts.custom:
        return run_ccx_extended(case, mesh, study, materials, geo.face_ids, workdir=run_dir, threads=opts.threads,
                                timeout=opts.timeout, cancel=opts.cancel)
    if variant.backend != "inhouse" and variant.backend not in opts.custom:
        raise NotRun(f"the harness has no way to apply this case's extensions for backend '{variant.backend}'",
                     code="extension_unsupported")
    applied = prepare_inhouse(case, mesh, study, geo.face_ids)
    result = runner(applied.mesh, applied.study, materials, **common, **applied.run_kwargs)
    problems = applied.problems(result)
    if problems:
        raise NotRun("the extension could not be confirmed in the result: " + "; ".join(problems),
                     code="extension_not_confirmed")
    return result, applied.how


def _fixed_temperature_faces(study: Any) -> frozenset[int]:
    return frozenset(int(i) for cond in study.thermal if getattr(cond, "kind", "") == "fixed_temperature"
                     for i in cond.faces.ids)


def _run_variant(report: CaseReport, case: Any, targets: Sequence[Any], level: str, variant: _Variant, mesh: Any,
                 study: Any, mesh_record: MeshRecord, geo: _Geometry, opts: _Options) -> _Solved | None:
    """Solve, read every target, append the run and target records. Returns the result for the parity check."""
    run_dir = opts.workdir / "runs" / case.id / level / variant.name.replace(":", "_")
    started = time.perf_counter()
    how: list[str] = []
    stop_note = None
    limit = _SolveLimit(opts.timeout, opts.cancel)
    try:
        materials = _materials(study, mesh)
        result, how = _call_runner(case, variant, mesh, _with_solver(study, variant, opts), materials, geo, opts, run_dir,
                                   limit)
    except JobCancelled:
        if not limit.passed:
            raise
        wall = time.perf_counter() - started
        _not_run(report, targets, level, variant, "failed", f"the solve was stopped at the time limit of {opts.timeout:g} s "
                 f"(after {wall:.1f} s)", "solve_timeout", mesh_record)
        report.runs[-1].wall_time = wall
        return None
    except NotRun as exc:
        _not_run(report, targets, level, variant, "skipped", exc.reason, exc.code, mesh_record)
        return None
    except (NotSupportedError, ImportError) as exc:
        message = exc.message if isinstance(exc, FeaError) else f"the runner could not be imported: {exc}"
        code = exc.code if isinstance(exc, FeaError) else "runner_missing"
        _not_run(report, targets, level, variant, "refused", message, code, mesh_record)
        return None
    except FeaError as exc:
        partial = getattr(exc, "partial", None)
        if not isinstance(partial, ResultSet):
            _not_run(report, targets, level, variant, "failed", f"{type(exc).__name__}: {exc.message}", exc.code,
                     mesh_record)
            report.runs[-1].wall_time = time.perf_counter() - started
            return None
        result, stop_note = partial, exc.message
        result.summary.setdefault("completed", False)
        if exc.details.get("last_load_factor") is not None:
            result.summary.setdefault("reached", exc.details["last_load_factor"])
    except Exception as exc:  # noqa: BLE001  a runner's bug must not stop the other cases
        log.exception("case %s, level %s, %s: the runner raised %s", case.id, level, variant.name, type(exc).__name__)
        _not_run(report, targets, level, variant, "failed", f"{type(exc).__name__}: {exc}", "runner_error", mesh_record)
        report.runs[-1].wall_time = time.perf_counter() - started
        return None
    wall = time.perf_counter() - started

    complete = result.summary.get("completed") is not False
    reached = None
    if not complete:
        reached = num(result.summary.get("reached"))
        if reached is None:
            states = [s for s in result.steps if s.kind not in SHAPE_STEP_KINDS]
            reached = num(states[-1].value) if states else None
    of_time = case.study.type in (StudyType.DYNAMIC, StudyType.QUASI_STATIC)
    prov = result.provenance
    extra = prov.model_extra or {}
    run = RunRecord(
        level=level, variant=variant.name, backend=variant.backend, integration=variant.integration,
        status="ran" if complete else "partial", n_nodes=mesh_record.n_nodes, n_elements=mesh_record.n_elements,
        wall_time=wall, solver=prov.linear_solver, precision=prov.precision, device=prov.device,
        threads=extra.get("threads") if isinstance(extra.get("threads"), int) else opts.threads, reached=reached,
        reached_quantity=str(result.summary.get("reached_quantity") or ("time" if of_time else "load factor")),
        failed_checks=[_short(f"{c.name}: {c.message}") for c in result.checks if c.status == "fail"],
        extensions=how, notes=[_short(n) for n in prov.notes],
    )
    if variant.backend == "inhouse" and opts.timeout is not None and wall > opts.timeout:
        run.notes.append(f"the solve ended after the time limit of {opts.timeout:g} s, in a stage that cannot be stopped; "
                         "its result is complete")
    if not complete:
        run.reason = _short(stop_note or result.summary.get("stop_reason") or "the run stopped before the full load")
    report.runs.append(run)
    for key, value in (prov.versions or {}).items():
        report.versions.setdefault(key, str(value))

    view = ResultView(mesh=mesh, result=result, materials=materials, face_ids=geo.face_ids, body_ids=geo.bodies,
                      fixed_temperature_faces=_fixed_temperature_faces(study), complete=complete, reached=reached)
    solved = _Solved(result=result, view=view)
    found: dict[str, TargetResult] = {}
    for t in evaluation_order(targets):
        ev = evaluate(t, view)
        j = judge(ev.value, t)
        solved.values[t.name] = num(ev.value)
        found[t.name] = TargetResult(
            target=t.name, level=level, variant=variant.name, value=num(ev.value), reference=float(t.value),
            error=num(j.error), relative_error=num(j.relative_error), fail_band=num(j.fail_band),
            warn_band=num(j.warn_band), verdict=j.verdict, warn=j.warn, reason=ev.reason, detail=ev.detail,
            n_nodes=mesh_record.n_nodes, wall_time=wall,
        )
        if ev.value is not None and num(ev.value) is None:
            found[t.name].reason = "the result is not a finite number"
    report.results += [found[t.name] for t in targets]
    return solved


def _copy_level(report: CaseReport, source: str, level: str, variant: _Variant) -> None:
    """Results of an identical mesh: copied from the level that was solved, not solved again."""
    note = f"identical mesh to level '{source}': results copied, not solved again"
    for run in [r for r in report.runs if r.level == source and r.variant == variant.name]:
        report.runs.append(run.model_copy(update={"level": level, "wall_time": None, "notes": [*run.notes, note]}))
    for res in [r for r in report.results if r.level == source and r.variant == variant.name]:
        report.results.append(res.model_copy(update={"level": level, "wall_time": None}))


# ------------------------------------------------------------------------------------------- parity
def _last_state(result: ResultSet, field_name: str) -> np.ndarray | None:
    steps = [s for s in result.steps if s.kind not in SHAPE_STEP_KINDS and field_name in s.node_fields]
    return np.asarray(steps[-1].node_fields[field_name], dtype=np.float64) if steps else None


def _common_state(a: ResultSet, b: ResultSet) -> tuple[ResultSet, ResultSet, float] | None:
    """Both results cut back to the highest load factor each has a converged state at; None when they share none."""
    def states(result: ResultSet) -> list[Any]:
        return [s for s in result.steps if s.kind not in SHAPE_STEP_KINDS]

    pairs = [(x, y) for x in states(a) for y in states(b)
             if abs(float(x.value) - float(y.value)) <= SAME_LOAD_FACTOR * max(abs(float(x.value)), 1e-300)]
    if not pairs:
        return None
    x, y = max(pairs, key=lambda pair: float(pair[0].value))
    return replace(a, steps=[x]), replace(b, steps=[y]), float(x.value)


def _relative_difference(a: np.ndarray | None, b: np.ndarray | None, *,
                         span: bool = False) -> tuple[float | None, float | None]:
    """Largest nodal difference over the size of ``b`` (its largest value, or its range), and that size."""
    if a is None or b is None or a.shape != b.shape or not (np.isfinite(a).all() and np.isfinite(b).all()):
        return None, None
    scale = float(b.max() - b.min()) if span else float(np.abs(b).max())
    if span and scale == 0.0:
        scale = float(np.abs(b).max())
    return (num(float(np.abs(a - b).max()) / scale) if scale > 0.0 else None), num(scale)


def _zero_band(targets: Sequence[Any], field_name: str) -> float | None:
    """The case's own idea of zero for a field: the tightest fail band of its zero-reference targets on it."""
    bands = [judge(0.0, t).fail_band for t in targets
             if t.value == 0 and getattr(t.extraction, "field", None) in PARITY_FIELDS[field_name]]
    bands = [b for b in bands if b]
    return min(bands) if bands else None


def _spectrum_difference(a: list[float], b: list[float], floor: float) -> float | None:
    pairs = [(x, y) for x, y in zip(a, b, strict=False) if x > floor and y > floor]
    return num(max(abs(x - y) / y for x, y in pairs)) if pairs else None


def _parity(level: str, variant: str, mine: _Solved, theirs: _Solved, targets: Sequence[Any],
            n_nodes: int | None) -> ParityRecord:
    """The in-house result against the CalculiX result on the same mesh: fields, spectra and target values."""
    from fea.verify.cases.base import RIGID_MODE_MAX_HZ

    record = ParityRecord(level=level, variant=variant, n_nodes=n_nodes)
    a, b = mine.result, theirs.result
    notes: list[str] = []
    states: tuple[ResultSet, ResultSet] | None = (a, b)
    if not (mine.view.complete and theirs.view.complete):
        common = _common_state(a, b)
        states = None if common is None else common[:2]
        notes.append("a run stopped early and the two have no converged state at the same load factor: fields are not "
                     "compared" if common is None else
                     f"a run stopped early: fields are compared at load factor {common[2]:.6g}, the highest one both "
                     "converged at")
    if states is not None:
        for name in PARITY_FIELDS:
            x, y = _last_state(states[0], name), _last_state(states[1], name)
            if x is None or y is None:
                continue
            band = _zero_band(targets, name)
            top = max(float(np.abs(x).max()), float(np.abs(y).max())) if x.size and y.size else 0.0
            if band is not None and top <= band:
                # both results are zero by the case's own tolerance: a ratio of two round-off fields says nothing
                record.fields[name], record.scales[name] = None, num(top)
                notes.append(f"{name}: both results are zero within the case's band ({top:.3g} against {band:.3g}), "
                             f"so no ratio is formed")
                continue
            record.fields[name], record.scales[name] = _relative_difference(x, y, span=name == "temperature")
    record.note = "; ".join(notes) or None
    fa, fb = mode_frequencies(a), mode_frequencies(b)
    if fa and fb:
        record.fields["frequency"] = _spectrum_difference(fa, fb, RIGID_MODE_MAX_HZ)
    la = sorted(float(s.value) for s in a.steps if s.kind == "buckling_mode" and float(s.value) > 0)
    lb = sorted(float(s.value) for s in b.steps if s.kind == "buckling_mode" and float(s.value) > 0)
    if la and lb:
        record.fields["load_factor"] = _spectrum_difference(la, lb, 0.0)
    for t in targets:
        x, y = mine.values.get(t.name), theirs.values.get(t.name)
        if x is None or y is None or t.value == 0:
            continue
        top = max(abs(x), abs(y))
        record.targets[t.name] = num(abs(x - y) / top) if top > 0 else 0.0
    known = [v for v in record.targets.values() if v is not None]
    record.worst_target = max(known) if known else None
    return record


# -------------------------------------------------------------------------------------- convergence
def _expected_order(target: Any) -> float | None:
    from fea.verify.convergence import TET10_EXPECTED_ORDER

    ex = target.extraction
    rate = RATE_BY_KIND.get(ex.kind) or RATE_BY_FIELD.get(getattr(ex, "field", ""))
    return TET10_EXPECTED_ORDER.get(rate) if rate else None


def _convergence(report: CaseReport, targets: Sequence[Any], variants: Sequence[_Variant]) -> list[ConvergenceRecord]:
    """Observed order of each target over the distinct meshes each variant solved."""
    from fea.verify.convergence import grid_convergence_index, observed_order

    usable = [m for m in report.meshes if m.status == "meshed" and m.same_mesh_as is None and m.h]
    usable.sort(key=lambda m: -m.h)  # coarse to fine
    kept: list[MeshRecord] = []
    for m in usable:
        if not kept or kept[-1].h / m.h >= MIN_REFINEMENT_RATIO:
            kept.append(m)
    dropped = [m.level for m in usable if m not in kept]
    if dropped and len(kept) >= 2:
        report.harness_notes.append(
            f"convergence: level(s) {', '.join(dropped)} left out, their mesh is the same size as a coarser level's "
            f"(size ratio below {MIN_REFINEMENT_RATIO:g})")
    out: list[ConvergenceRecord] = []
    for variant in variants:
        for t in targets:
            if t.extraction.kind in NO_CONVERGENCE_KINDS:
                continue
            points = []
            for m in kept:
                r = report.result(t.name, m.level, variant.name)
                if r is not None and r.value is not None:
                    points.append((m.level, float(m.h), float(r.value)))
            if len(points) < 2:
                continue
            levels, sizes, values = (list(x) for x in zip(*points, strict=True))
            expected = _expected_order(t)
            rec = ConvergenceRecord(target=t.name, variant=variant.name, levels=levels, sizes=sizes, values=values,
                                    expected_order=expected)
            notes = []
            errors = [abs(v - float(t.value)) for v in values]
            # the size of the quantity: its reference, or for a zero reference the case's largest in the same unit
            scale = abs(float(t.value)) or max((abs(float(o.value)) for o in targets if o.unit == t.unit), default=0.0)
            floor = ROUNDOFF_FRACTION * (scale or max(abs(v) for v in values))
            if t.value == 0:  # a zero reference: what the target's own tightest band calls zero is not an error to fit
                bands = judge(0.0, t)
                floor = max(floor, min(b for b in (bands.warn_band, bands.fail_band) if b) if (
                    bands.warn_band or bands.fail_band) else 0.0)
            if all(e <= floor for e in errors):
                notes.append("the value is zero within the target's tightest band on every level: no order to measure"
                             if t.value == 0 else
                             "the value is at round-off on every level: there is no order to measure")
            elif any(e <= floor for e in errors):
                notes.append("the error is at round-off on one level: no order against the reference")
            else:
                try:
                    fit = observed_order(errors, sizes, expected=expected)
                    rec.order_vs_reference = num(fit.order)
                    rec.pairwise_vs_reference = [x for x in (num(p) for p in fit.pairwise) if x is not None]
                except FeaError as exc:
                    notes.append(f"no order against the reference: {exc.message}")
            if len(points) >= 3 and not all(e <= floor for e in errors):
                f3, f2, f1 = values[-3:]
                ratios = (sizes[-3] / sizes[-2], sizes[-2] / sizes[-1])
                try:
                    gci = grid_convergence_index(f3, f2, f1, ratios, expected_order=expected)
                    rec.order_three_grid = num(gci.order)
                    rec.convergence = gci.convergence
                    rec.extrapolated = num(gci.extrapolated)
                    rec.fine_grid_band = num(gci.band)
                    rec.in_asymptotic_range = gci.in_asymptotic_range
                    if rec.extrapolated is not None and t.value != 0:
                        rec.extrapolated_relative_error = num((rec.extrapolated - float(t.value)) / abs(float(t.value)))
                    notes += [n for n in gci.notes if "no expected order" not in n]
                except FeaError as exc:
                    notes.append(f"no three-grid estimate: {exc.message}")
            elif len(points) < 3:
                notes.append("two distinct meshes: the asymptotic range cannot be judged")
            rec.note = "; ".join(notes) or None
            out.append(rec)
    return out


# ------------------------------------------------------------------------------------------ run_case
def _header(case: Any, opts: _Options) -> tuple[CaseReport, list[Any]]:
    targets, source, notes = _targets(case, opts)
    report = CaseReport(
        id=case.id, title=case.title, study_type=case.study_type.value, tier=case.tier, source=case.source.text(),
        needs_ccx=case.needs_ccx, targets_from=source, target_notes=notes, targets=[_info(t) for t in targets],
        extensions=describe(case), caveats=list(case.traps), notes=list(case.notes),
    )
    return report, targets


def _broken_case(case: Any, exc: BaseException, opts: _Options) -> CaseReport:
    """The report of a case the harness could not even set up: every target is 'not run' with the error."""
    message = exc.message if isinstance(exc, FeaError) else str(exc)
    reason = _short(f"the case could not be set up: {type(exc).__name__}: {message}")
    try:
        report, targets = _header(case, opts)
    except Exception:  # noqa: BLE001  the case's own targets cannot be read either
        log.exception("case %s: its targets could not be read", getattr(case, "id", "?"))
        report = CaseReport(id=str(getattr(case, "id", "?")), title=str(getattr(case, "title", "")),
                            study_type=str(getattr(getattr(case, "study_type", ""), "value", "")),
                            tier=str(getattr(case, "tier", "")))
        targets = []
    report.status, report.reason = "not_run", reason
    for variant in opts.variants():
        _not_run(report, targets, opts.levels[-1], variant, "failed", reason, "case_setup_failed")
    summarize([report], [v.name for v in opts.variants()], list(LEVELS))
    return report


def _preset_notes(case: Any, opts: _Options) -> list[str]:
    """Which of the presets run use the same integration rules for this study type."""
    from fea.fem.shape import INTEGRATION_RULES

    matrices = MATRICES_BY_STUDY.get(case.study_type.value)
    if not matrices or "inhouse" not in opts.backends or len(opts.integration) < 2:
        return []
    groups: dict[tuple[int, ...], list[str]] = {}
    for preset in opts.integration:
        groups.setdefault(tuple(INTEGRATION_RULES[preset][m] for m in matrices), []).append(preset)
    where = "" if case.study_type.value in ONE_LOAD_RULE else (
        " unless a loaded face is curved: 'calculix' also takes CalculiX's own rule for loads on faces")
    return [f"integration presets {' and '.join(names)} use the same matrix rules for a {case.study_type.value} study "
            f"({', '.join(f'{m} {p} points' for m, p in zip(matrices, rule, strict=True))}): equal numbers are expected"
            f"{where if 'calculix' in names else ''}"
            for rule, names in groups.items() if len(names) > 1]


def run_case(
    case: Any,
    *,
    backends: Sequence[str] | str = BACKENDS,
    levels: Sequence[str] | str | None = None,
    workdir: str | Path,
    integration: Sequence[str] | str | None = None,
    threads: int | None = None,
    max_nodes: int = DEFAULT_MAX_NODES,
    timeout: float | None = DEFAULT_SOLVE_TIMEOUT_S,
    runners: Mapping[str, Runner] | None = None,
    keep_files: bool = False,
    device: str | None = None,
    progress: Callable[[float | None, str], None] | None = None,
    cancel: Any = None,
) -> CaseReport:
    """Run one benchmark case (a ``BenchmarkCase``, a ``WaitingCase`` or an id) and return what every target came to.

    ``backends``: "inhouse", "ccx" or both. ``levels``: mesh levels to run, default all three the case defines.
    ``integration``: in-house integration presets, each run as its own variant ``inhouse:<preset>``; default
    ``DEFAULT_INTEGRATION``. ``threads``: solver threads (default: the machine setting). ``max_nodes``: a mesh
    above it is reported, not solved. ``timeout``: seconds one solve may take in either engine (None: no limit); a solve
    that does not finish in it is "not run" with that reason. ``runners``: replacement
    solve functions by backend name, called as ``runner(mesh, study, materials, *, workdir, threads, timeout,
    cancel, progress, keep_files, **extra)``; a runner that raises ``NotSupportedError`` or ``ImportError`` gives
    "not run". ``device``: "cpu" or "gpu" to override the case's own solver device. Files go under ``workdir``.
    """
    opts = _options(workdir=workdir, backends=backends, levels=levels, integration=integration, threads=threads,
                    max_nodes=max_nodes, timeout=timeout, runners=dict(runners or {}), keep_files=keep_files,
                    device=device, progress=progress, cancel=cancel)
    return _run_case(case, opts)


def _run_case(case: Any, opts: _Options) -> CaseReport:
    if isinstance(case, str):
        from fea.verify.cases import get_case

        case = get_case(case)
    case = with_waiting_targets(case)
    started = time.perf_counter()
    report, targets = _header(case, opts)
    report.harness_notes += _preset_notes(case, opts)
    variants = opts.variants()
    try:
        geo = _geometry(case, opts)
    except JobCancelled:
        raise
    except (NotRun, FeaError) as exc:
        reason = exc.reason if isinstance(exc, NotRun) else f"{exc.code}: {exc.message}"
        report.status, report.reason = "not_run", _short(f"the geometry could not be built or imported: {reason}")
        for variant in variants:
            _not_run(report, targets, opts.levels[-1], variant, "skipped", report.reason, "geometry_failed")
        report.seconds = time.perf_counter() - started
        return report

    seen: dict[str, str] = {}
    total = max(1, len(opts.levels) * len(variants))
    done = 0
    for level in opts.levels:
        _check_cancel(opts.cancel)
        record, mesh, study = _mesh(case, level, geo, opts, seen)
        report.meshes.append(record)
        if mesh is not None:
            for key in ("gmsh", "occ"):
                value = (mesh.meta.get("versions") or {}).get(key)
                if value:
                    report.versions.setdefault(key, str(value))
        solved: dict[str, _Solved] = {}
        for variant in variants:
            _check_cancel(opts.cancel)
            if opts.progress is not None:
                opts.progress(done / total, f"{case.id}: {level}, {variant.name}")
            done += 1
            if mesh is None:
                _not_run(report, targets, level, variant, "skipped", record.reason or "the mesh could not be made",
                         "mesh_over_budget" if record.status == "over_budget" else "mesh_failed", record)
            elif record.same_mesh_as is not None and any(r.level == record.same_mesh_as for r in report.runs):
                _copy_level(report, record.same_mesh_as, level, variant)
            else:
                outcome = _run_variant(report, case, targets, level, variant, mesh, study, record, geo, opts)
                if outcome is not None:
                    solved[variant.name] = outcome
        if "ccx" in solved:
            report.parity += [_parity(level, name, mine, solved["ccx"], targets, record.n_nodes)
                              for name, mine in solved.items() if name != "ccx"]
        solved.clear()
    report.convergence = _convergence(report, targets, variants)
    if not any(r.status in ("ran", "partial") for r in report.runs):
        report.status = "not_run"
        reasons = sorted({r.reason for r in report.runs if r.reason})
        report.reason = _short("no variant solved any level: " + " | ".join(reasons))
    report.seconds = time.perf_counter() - started
    summarize([report], [v.name for v in variants], list(LEVELS))  # fills the case's own headline counts
    return report


# ------------------------------------------------------------------------------------------- run_all
def select_cases(cases: Sequence[Any] | None = None, *, study_types: Sequence[str] | None = None,
                 tiers: Sequence[str] | None = None) -> list[Any]:
    """Benchmark cases by id (default all, in the registry's order), filtered by study type and tier."""
    from fea.verify.cases import all_cases, get_case

    if cases is None:
        chosen = list(all_cases().values())
    else:
        chosen = [with_waiting_targets(get_case(c) if isinstance(c, str) else c) for c in cases]
    if study_types:
        chosen = [c for c in chosen if c.study_type.value in set(study_types)]
    if tiers:
        chosen = [c for c in chosen if c.tier in set(tiers)]
    return chosen


def _environment(opts: _Options) -> dict[str, Any]:
    return {"platform": platform.platform(), "python": platform.python_version(), "cpu_count": os.cpu_count(),
            "threads_per_solve": opts.threads}


def _settings(opts: _Options) -> dict[str, Any]:
    """The settings of a run that a stored result must share, by the names a caller knows."""
    return {"backends": opts.backends, "levels": opts.levels, "integration": opts.integration, "threads": opts.threads,
            "max_nodes": opts.max_nodes, "time limit": opts.timeout, "device": opts.device or "as each study asks"}


def _assemble(cases: list[CaseReport], opts: _Options, started: datetime, t0: float, notes: list[str], *,
              reused: Sequence[str] = (), complete: bool = True,
              manufactured: Sequence[ManufacturedRecord] = ()) -> VerificationReport:
    from fea.fem.shape import INTEGRATION_RULES

    variants = [v.name for v in opts.variants()]
    versions: dict[str, str] = {}
    for c in cases:
        for key, value in c.versions.items():
            versions.setdefault(key, value)
    finished = datetime.now(UTC)
    report = VerificationReport(
        date=datetime.now().strftime("%Y-%m-%d"), started=started.isoformat(timespec="seconds"),
        finished=finished.isoformat(timespec="seconds"), seconds=time.perf_counter() - t0,
        backends=list(opts.backends), variants=variants, integration=list(opts.integration),
        integration_rules={p: dict(INTEGRATION_RULES[p]) for p in opts.integration}, levels=list(opts.levels),
        max_nodes=opts.max_nodes, threads=opts.threads, solve_timeout=opts.timeout, device=opts.device,
        reused=list(reused), complete=complete,
        targets_source=opts.targets_source, versions=versions, environment=_environment(opts),
        notes=[
            "Wall times are indicative only: the machine was shared with other work during the run.",
            "The runners are called directly; they do not run the study preflight.",
            "The harness sets the integration preset and the thread count on each study and nothing else."
            if opts.device is None else
            f"The harness sets the integration preset, the thread count and the device ('{opts.device}') on each study "
            "and nothing else.",
            *([PARITY_FLOOR_NOTE] if "ccx" in opts.backends and "inhouse" in opts.backends else []),
            *notes,
        ],
        cases=cases, manufactured=list(manufactured), summary=summarize(cases, variants, list(LEVELS)),
    )
    if cases and nothing_read(report):
        report.notes.insert(0, "No target was read, so no case was checked: 'Not run' says why.")
    return report


def _made_with(case: Any, opts: _Options, source: str) -> dict[str, str]:
    try:
        targets, _, _ = _targets(case, opts)
    except Exception as exc:  # noqa: BLE001  a case that cannot be read is reported by the run, and never reused
        return {"case": f"{UNKNOWN}{type(exc).__name__}: {exc}"}
    return fingerprint(case, targets, _settings(opts), source=source, custom=sorted(opts.custom & set(opts.backends)))


def run_all(
    cases: Sequence[Any] | None = None,
    *,
    backends: Sequence[str] | str = BACKENDS,
    levels: Sequence[str] | str | None = None,
    workdir: str | Path,
    integration: Sequence[str] | str | None = None,
    threads: int | None = None,
    max_nodes: int = DEFAULT_MAX_NODES,
    timeout: float | None = DEFAULT_SOLVE_TIMEOUT_S,
    runners: Mapping[str, Runner] | None = None,
    keep_files: bool = False,
    device: str | None = None,
    study_types: Sequence[str] | None = None,
    tiers: Sequence[str] | None = None,
    progress: Callable[[float | None, str], None] | None = None,
    cancel: Any = None,
    write: bool = True,
    reuse: bool = False,
    manufactured: bool = False,
) -> VerificationReport:
    """Run benchmark cases (default all) and return the report; with ``write`` also ``report.json`` and ``report.md``.

    The arguments are those of ``run_case``. ``cases`` is a list of ids or cases; ``study_types`` and ``tiers``
    filter it. Progress is reported per case and cancellation is checked between solves; a cancelled run writes
    the report of the cases finished so far and raises ``JobCancelled``. The report is written after every case, marked
    as not complete until the last one, so a process that is ended leaves what it had. Each finished case is also
    written to ``<workdir>/cases/<id>.json``. ``reuse`` reads those back instead of solving the case again, but only
    a case whose definition, targets, settings, code, packages, CalculiX and machine are those of this run and in
    which nothing failed, from the geometry to the solves (one that used up the same time limit is not repeated); any other is solved again. The
    notes of the report say which was done and why. ``manufactured`` also solves the manufactured solutions
    (``fea.verify.harness_manufactured``) with the in-house engine, before the first case and always anew; they take
    seconds and stand in the report beside the targets, not among them.
    """
    from fea.verify.harness_report import portable, write_reports

    opts = _options(workdir=workdir, backends=backends, levels=levels, integration=integration, threads=threads,
                    max_nodes=max_nodes, timeout=timeout, runners=dict(runners or {}), keep_files=keep_files,
                    device=device, progress=None, cancel=cancel)
    if manufactured and "inhouse" not in opts.backends:
        raise InputError("the manufactured solutions are solved by the in-house engine, which this run leaves out",
                         code="manufactured_needs_inhouse", hint="add 'inhouse' to the backends, or leave them out")
    chosen = select_cases(cases, study_types=study_types, tiers=tiers)
    source = source_state()
    # geometry and meshes of other code are not taken from the folder either
    opts.store = f"ws_{uuid.uuid4().hex[:8] if source.startswith(UNKNOWN) else source[:8]}"
    started, t0 = datetime.now(UTC), time.perf_counter()
    case_dir = opts.workdir / "cases"
    if write:
        case_dir.mkdir(parents=True, exist_ok=True)
    done: list[CaseReport] = []
    notes: list[str] = []
    reused: list[str] = []
    cancelled: JobCancelled | None = None
    solved: list[ManufacturedRecord] = []
    if manufactured:
        from fea.verify.harness_manufactured import run_manufactured

        if progress is not None:
            progress(0.0, "manufactured solutions")
        try:
            solved = run_manufactured(threads=opts.threads, device=device, check=lambda: _check_cancel(cancel))
        except JobCancelled as exc:
            cancelled = exc
            notes.append(f"the run was cancelled before its first case; the manufactured solutions and {len(chosen)} case(s) "
                         "are missing from this report")
    for i, case in enumerate(chosen if cancelled is None else ()):
        if progress is not None:
            progress(i / max(1, len(chosen)), f"case {i + 1} of {len(chosen)}: {case.id}")
        stored = case_dir / f"{case.id}.json"
        made_with = _made_with(case, opts, source)
        if reuse:
            earlier, why = read_stored(stored, made_with)
            if earlier is not None:
                done.append(earlier)
                reused.append(case.id)
                notes.append(f"case {case.id}: read back from an earlier run in this folder (finished {earlier.finished}), "
                             "not solved again")
                continue
            if why:
                notes.append(f"case {case.id}: solved again, its stored result was not used: {why}")
        try:
            _check_cancel(cancel)
            report = _run_case(case, opts)
        except JobCancelled as exc:
            cancelled = exc
            notes.append(f"the run was cancelled during case {i + 1} of {len(chosen)} ({case.id}); "
                         f"{len(chosen) - i} case(s) are missing from this report")
            break
        except Exception as exc:  # noqa: BLE001  one case that cannot be set up must not stop the others
            log.exception("case %s could not be run: %s", case.id, type(exc).__name__)
            report = _broken_case(case, exc, opts)
        if source_state() != source:
            made_with["source"] = f"{UNKNOWN}a source file was edited while the case ran"
        report.made_with, report.finished = made_with, datetime.now(UTC).isoformat(timespec="seconds")
        report = portable(report, opts.workdir)
        done.append(report)
        if write:
            stored.write_text(report.model_dump_json(indent=1), encoding="utf-8")
            if i + 1 < len(chosen):
                so_far = [*notes, f"{len(done)} of {len(chosen)} case(s) were done when this was written"]
                write_reports(_assemble(done, opts, started, t0, so_far, reused=reused, complete=False, manufactured=solved),
                              opts.workdir)
    report = portable(_assemble(done, opts, started, t0, notes, reused=reused, complete=cancelled is None,
                                manufactured=solved), opts.workdir)
    if write:
        report.paths = write_reports(report, opts.workdir)
    if progress is not None and cancelled is None:
        progress(1.0, f"{len(done)} case(s) done")
    if cancelled is not None:
        raise cancelled
    return report


def load_report(path: str | Path) -> VerificationReport:
    """Read a ``report.json`` written by ``run_all``."""
    return VerificationReport.model_validate_json(Path(path).read_text(encoding="utf-8"))
