"""Verification commands: list the benchmark cases, run them through the engines, read the last report.

The work is in ``fea.verify.harness``. Module import stays light: the harness, the cases (which load the CAD
kernel) and the solvers are imported inside the handlers. Answers are kept well under the size above which an
MCP client drops the text copy; the full numbers are in the report files the answers point to.
"""

from __future__ import annotations

import json
import logging
import re
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from fea.core.errors import InputError, NotFoundError
from fea.engine.registry import Context, command

log = logging.getLogger(__name__)

#: Folder under the workspace that holds one sub-folder per verification run.
RUNS_FOLDER = "verify"
#: File in that folder that names the last finished run.
LAST_POINTER = "last.json"
#: Worst misses shown in an answer (the report files hold more).
WORST_SHOWN = 5
#: Most earlier runs named in a ``verify.report`` answer.
RUNS_LISTED = 20
#: Most not-run lines in an answer (the report files hold all of them).
NOT_RUN_LISTED = 25
#: Most lines about mesh levels that were not solved in an answer (the report files hold all of them).
LEVELS_LISTED = 10
#: Longest reason or note in an answer.
TEXT_LIMIT = 240
#: Largest answer, in characters of JSON: an MCP client drops the text copy above 20,000.
ANSWER_BUDGET = 16_000
#: Reason length when an answer has to shrink.
SHORT_TEXT_LIMIT = 80
#: The node budget and solve time limit offered by default (the harness's own defaults, repeated here so that this
#: module does not import the harness at load time).
MAX_NODES_DEFAULT = 300_000
SOLVE_TIMEOUT_DEFAULT_S = 3600.0
#: About how many minutes every case up to a tier takes on three mesh levels: (in-house alone, both engines). From
#: runs on 2026-12-23 on the first workstation, whose compute card drove no display, not on this machine. T0 is measured; the others are
#: rounded up for levels not measured, and with both engines assume that CalculiX's contact solves (static Hertz on the
#: fine mesh, the two bars on the medium and fine ones) use up the default time limit. A guide, not a limit.
TIER_MINUTES = {"T0": (5, 12), "T1": (25, 360), "T2": (60, 400)}
TIER_USE = {"T0": "per commit: closed forms, small meshes", "T1": "nightly: adds the NAFEMS, nonlinear and most impact cases",
            "T2": "weekly: every case"}
RUN_NAME_PATTERN = r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,63}$"

Level = Literal["coarse", "medium", "fine"]
Backend = Literal["inhouse", "ccx"]
Preset = Literal["standard", "full", "calculix"]


class _Args(BaseModel):
    model_config = ConfigDict(extra="forbid")


def _clip(text: str | None, limit: int = TEXT_LIMIT) -> str | None:
    if text is None:
        return None
    line = " ".join(text.split())
    return line if len(line) <= limit else line[: limit - 3] + "..."


# ------------------------------------------------------------------------------------------- list
class ListArgs(_Args):
    study_type: str | None = Field(None, description="only cases of this study type, e.g. static, modal, thermal")
    tier: str | None = Field(None, description="only cases of this verification tier: T0, T1 or T2")
    case: str | None = Field(None, description="a case id: also return that case's targets with reference and tolerance")


class CaseItem(BaseModel):
    id: str
    title: str
    study_type: str
    tier: str
    targets: list[str] = Field(description="target names")
    needs: list[str] = Field(default_factory=list, description="loads or supports the harness applies itself")
    ccx_only: bool = Field(False, description="the case's builder marked it as CalculiX-only")


class TargetItem(BaseModel):
    name: str
    quantity: str
    reference: float
    unit: str
    tolerance: str
    status: str = Field(description="confirmed, or unconfirmed = not a pass criterion")
    read_by: str = Field(description="kind of extraction rule")
    source: str


class TierItem(BaseModel):
    tiers: list[str] = Field(description="pass this as 'tiers' to verify.run")
    n_cases: int
    minutes_inhouse: int = Field(description="about how long with backends=['inhouse'], three mesh levels, timed on another workstation")
    minutes_both: int = Field(description="about how long with CalculiX too; its contact solves run to solve_timeout, so a lower one shortens it, timed on another workstation")
    use: str


class ListOutput(BaseModel):
    n_cases: int
    n_targets: int
    targets_source: str = Field(description="where a run reads references and tolerances from")
    cases: list[CaseItem]
    choices: list[TierItem] = Field(description="how much to run, shortest first; the last one is every case")
    case_targets: list[TargetItem] | None = Field(None, description="targets of the case asked for")
    case_caveats: list[str] | None = Field(None, description="the case builder's warnings")
    notes: list[str] = Field(default_factory=list)


def _refuse_unknown(given: list[str] | None, cases: list[Any], what: str) -> None:
    """Refuse a study type or a tier that no benchmark case has, with the ones there are. Such a filter matched nothing, and
    zero cases read as 'nothing to verify' in verify.list and as a run without a miss in verify.run."""
    known = sorted({c.tier if what == "tier" else c.study_type.value for c in cases})
    unknown = [v for v in given or [] if v not in known]
    if unknown:
        raise InputError(f"no benchmark case has the {what} {', '.join(repr(_clip(v, 40)) for v in unknown)}", code=f"unknown_{what.replace(' ', '_')}",
                         hint=f"the {what}s of the cases: {', '.join(known)}")


def _choices(cases: list[Any]) -> list[TierItem]:
    """The tiers as growing sets, counted from the registry, with the time each took."""
    names = sorted({c.tier for c in cases})
    return [TierItem(tiers=names[: i + 1], n_cases=sum(c.tier in names[: i + 1] for c in cases),
                     minutes_inhouse=TIER_MINUTES[name][0],
                     minutes_both=TIER_MINUTES[name][1], use=TIER_USE[name]) for i, name in enumerate(names)]


@command("verify.list", summary="List the benchmark cases and their targets (reference values and tolerances for one case).",
         input=ListArgs, output=ListOutput, tags=("verify",))
def list_cases(ctx: Context, args: ListArgs) -> ListOutput:
    """Read-only and quick. Use it to pick case ids for verify.run, and to see how many cases each tier has and about
    how long it takes ('choices') before starting one. With ``case`` it also returns that case's
    targets: what is compared, the reference value, the tolerance bands and where the reference comes from."""
    from fea.verify.cases import all_cases
    from fea.verify.harness import current_targets
    from fea.verify.harness_extensions import describe

    cases = list(all_cases().values())
    if args.case is not None and args.case not in {c.id for c in cases}:
        raise NotFoundError(f"no benchmark case '{args.case}'", hint="call verify.list without 'case' for the ids")
    _refuse_unknown(None if args.study_type is None else [args.study_type], cases, "study type")
    _refuse_unknown(None if args.tier is None else [args.tier], cases, "tier")
    shown = [c for c in cases
             if (args.study_type is None or c.study_type.value == args.study_type)
             and (args.tier is None or c.tier == args.tier)]
    out = ListOutput(
        n_cases=len(shown), n_targets=sum(len(c.targets) for c in shown), targets_source="",
        cases=[CaseItem(id=c.id, title=c.title, study_type=c.study_type.value, tier=c.tier,
                        targets=[t.name for t in c.targets], needs=describe(c), ccx_only=c.needs_ccx) for c in shown],
        choices=_choices(cases),
    )
    one = next((c for c in cases if c.id == args.case), cases[0] if cases else None)
    if one is not None:
        infos, source, notes = current_targets(one)
        out.targets_source = source
        if args.case is not None:
            out.case_targets = [TargetItem(name=t.name, quantity=t.quantity, reference=t.reference, unit=t.unit,
                                           tolerance=t.tolerance, status=t.status, read_by=t.extraction,
                                           source=t.citation) for t in infos]
            out.case_caveats = [_clip(x) or "" for x in one.traps]
            out.notes = notes
    return out


# -------------------------------------------------------------------------------------------- run
class RunArgs(_Args):
    # an empty list selects nothing: it is refused, where it ran no case and the job 'succeeded'
    cases: list[str] | None = Field(None, min_length=1, description="case ids from verify.list; default all cases")
    study_types: list[str] | None = Field(None, min_length=1, description="only cases of these study types")
    tiers: list[str] | None = Field(None, min_length=1, description="only cases of these tiers (T0, T1, T2)")
    backends: list[Backend] = Field(default_factory=lambda: ["inhouse", "ccx"], min_length=1,
                                    description="engines to run: the in-house solvers, CalculiX, or both")
    levels: list[Level] | None = Field(None, min_length=1, description="mesh levels to run; default coarse, medium and fine")
    integration: list[Preset] | None = Field(
        None, min_length=1, description="in-house integration presets, each run as its own variant; default calculix and standard")
    max_nodes: int = Field(MAX_NODES_DEFAULT, ge=1, description="a mesh with more nodes is reported as not run")
    threads: int | None = Field(None, ge=1, description="solver threads per solve; default the machine setting")
    solve_timeout: float | None = Field(SOLVE_TIMEOUT_DEFAULT_S, gt=0, description=(
        "seconds one solve may take, in either engine; one that takes longer is reported as not run"))
    device: Literal["cpu", "gpu"] | None = Field(None, description="force the in-house solvers onto this device; default as each case asks")
    name: str | None = Field(None, pattern=RUN_NAME_PATTERN,
                             description="folder name of this run under <workspace>/verify; default run_<UTC time>")
    manufactured: bool | None = Field(None, description=(
        "also solve problems with a chosen exact solution in-house and judge how fast the error falls (seconds); "
        "default yes, unless 'cases' or 'study_types' pick some cases or the in-house solvers are left out"))
    reuse: bool = Field(False, description="continue the run called 'name': read back its cases whose definition, settings, code and machine are unchanged")


class VariantCounts(BaseModel):
    variant: str = Field(description="inhouse:<integration preset> or ccx")
    targets: int
    passed: int
    warned: int = Field(description="passed, but outside the warn band")
    missed: int
    not_run: int


class MissItem(BaseModel):
    case: str
    target: str
    variant: str
    level: str
    value: float | None
    reference: float
    unit: str
    relative_error: float | None = Field(description="signed; None when the reference is zero")
    band_ratio: float | None = Field(description="deviation as a multiple of the allowed deviation")


class NotRunItem(BaseModel):
    case: str
    variants: list[str]
    targets: int
    waiting: bool = Field(description="no variant could run the case at any level")
    reason: str


class CaseRunItem(BaseModel):
    id: str
    status: str = Field(description="ran or not_run")
    counts: dict[str, str] = Field(description="variant -> 'pass/miss/not run @ finest level solved'")
    worst_miss: str | None = None
    coarser_misses: dict[str, int] = Field(default_factory=dict,
                                           description="level -> targets some variant missed on that coarser mesh")


class ReportSummary(BaseModel):
    run: str = Field(description="name of the run's folder")
    date: str
    n_cases: int
    n_targets: int
    counting_rule: str
    variants: list[VariantCounts]
    by_level: dict[str, dict[str, str]] = Field(
        default_factory=dict, description="variant -> mesh level -> 'pass/miss/not run' over every target at that level")
    worst_misses: list[MissItem]
    not_run: list[NotRunItem] = Field(default_factory=list, description="targets with no value, by case and reason")
    levels_not_solved: list[str] = Field(default_factory=list, description="mesh levels asked for and not solved, with the reason; "
                                         "the counts use the finest level that was solved")
    unconfirmed: list[str] = Field(default_factory=list, description="values read against an unconfirmed reference: not counted")
    manufactured: list[str] = Field(default_factory=list, description=(
        "one line per manufactured solution of the in-house engine, not in the counts; empty when the run was not asked for them"))
    cases: list[CaseRunItem] = Field(description="one line per case; with 'case' only that case")
    reused: list[str] = Field(default_factory=list, description="cases read back from an earlier run in the folder, not solved again")
    complete: bool = Field(True, description="false when the run was cancelled or had not finished")
    seconds: float | None = None
    json_path: str
    markdown_path: str
    notes: list[str] = Field(default_factory=list)


def _not_run(summary: Any) -> tuple[list[NotRunItem], list[str]]:
    """The not-run lines merged over variants that share a reason; at most ``NOT_RUN_LISTED``, with a note beyond."""
    merged: dict[tuple[str, str, int], list[str]] = {}
    for x in summary.not_run:
        merged.setdefault((x.case, x.reason, x.targets), []).append(x.variant)
    waiting = {c.id for c in summary.cases if c.status == "not_run"}
    items = [NotRunItem(case=case, variants=variants, targets=n, waiting=case in waiting,
                        reason=_clip(reason, SHORT_TEXT_LIMIT * 2) or "")
             for (case, reason, n), variants in merged.items()]
    note = ([f"{len(items) - NOT_RUN_LISTED} more not-run line(s) are in the report files"]
            if len(items) > NOT_RUN_LISTED else [])
    return items[:NOT_RUN_LISTED], note


def _levels(summary: Any) -> tuple[list[str], list[str]]:
    """The levels that were not solved, merged over variants that share a reason, with a note beyond ``LEVELS_LISTED``."""
    merged: dict[tuple[str, str, str], list[str]] = {}
    for x in summary.unsolved_levels:
        merged.setdefault((x.case, x.level, f"{x.status}: {x.reason}"), []).append(x.variant)
    lines = [f"{case}, {level} [{', '.join(variants)}]: {_clip(why, SHORT_TEXT_LIMIT)}" for (case, level, why), variants in merged.items()]
    return lines[:LEVELS_LISTED], ([f"{len(lines) - LEVELS_LISTED} more level(s) that were not solved are in the report files"]
                                   if len(lines) > LEVELS_LISTED else [])


def _manufactured(report: Any) -> list[str]:
    out = []
    for r in report.manufactured:
        value = "" if r.value is None else f" {r.value:.4g}, asked {f'{r.expected:g} within {r.limit:g}' if r.expected else f'at most {r.limit:g}'}"
        out.append(_clip(f"{r.name}: {r.verdict}{value}{f' ({r.reason})' if r.reason else ''}", 2 * SHORT_TEXT_LIMIT) or "")
    return out


def _summary(report: Any, name: str, folder: Path) -> ReportSummary:
    s = report.summary
    not_run, more = _not_run(s)
    levels, more_levels = _levels(s)
    return ReportSummary(
        not_run=not_run,
        run=name, date=report.date, n_cases=s.n_cases, n_targets=s.n_targets, counting_rule=s.rule,
        variants=[VariantCounts(variant=v, targets=c.total, passed=c.passed, warned=c.warned, missed=c.missed,
                                not_run=c.not_run) for v, c in s.per_variant.items()],
        worst_misses=[MissItem(case=m.case, target=m.target, variant=m.variant, level=m.level, value=m.value,
                               reference=m.reference, unit=m.unit, relative_error=m.relative_error,
                               band_ratio=m.band_ratio) for m in s.worst_misses[:WORST_SHOWN]],
        by_level={v: {level: f"{c.passed}/{c.missed}/{c.not_run}" for level, c in levels.items()}
                  for v, levels in s.by_level.items()},
        cases=[CaseRunItem(id=c.id, status=c.status, counts=c.per_variant, worst_miss=_clip(c.worst_miss),
                           coarser_misses=c.coarser_misses) for c in s.cases],
        levels_not_solved=levels, unconfirmed=[_clip(x) or "" for x in s.unconfirmed[:NOT_RUN_LISTED]],
        manufactured=_manufactured(report), reused=report.reused, complete=report.complete,
        seconds=report.seconds, json_path=str(folder / "report.json"), markdown_path=str(folder / "report.md"),
        notes=[*[_clip(n) or "" for n in report.notes], *more, *more_levels],
    )


def _needs_gpu(args: RunArgs) -> bool:
    """In-house runs use the card where there is one; CalculiX alone does not. Without a card the job takes a CPU lane."""
    from fea.solvers.api import gpu_present

    return "inhouse" in args.backends and args.device != "cpu" and gpu_present()


def _runs_root(ctx: Context) -> Path:
    return Path(ctx.workspace.root) / RUNS_FOLDER


@command("verify.run",
         summary="Run benchmark cases through the in-house solvers and CalculiX and compare every target with its reference.",
         input=RunArgs, output=ReportSummary, long_running=True, read_only=False, gpu_for=_needs_gpu, tags=("verify",))
def run(ctx: Context, args: RunArgs) -> ReportSummary:
    """Long, and it needs the GPU for the in-house engine. Every case on three mesh levels with both engines takes
    hours; tell the owner before starting that. Shorter: tiers=["T0"] (minutes), backends=["inhouse"], a few cases,
    or levels=["coarse"]; verify.list gives the number of cases and about how many minutes for each tier. For each
    case it builds the geometry, meshes each level, solves with every variant, reads each target and judges it
    against the tolerance read at run time. Progress is reported per case; cancelling stops between solves and
    keeps the report of the cases already finished. A target outside its fail band is a miss; a solve that did
    not happen, or that passed solve_timeout, is 'not run' with the reason. A run that was cancelled is continued with
    its name and reuse=true: finished cases are read back when nothing they depend on has changed, and solved again
    when something has. A run by tier, or of every case, also solves manufactured solutions in-house: problems with a chosen
    exact answer, whose error must fall at the design rate of the element. Returns the summary; the full tables are in the two report files
    (JSON and Markdown) under <workspace>/verify/<name>. Read it again later with verify.report. A selection that leaves
    no case is refused, with the study types and tiers there are: a run of no case has no miss, and is no pass."""
    from fea.verify.cases import all_cases
    from fea.verify.harness import run_all, select_cases

    known = list(all_cases().values())
    _refuse_unknown(args.study_types, known, "study type")
    _refuse_unknown(args.tiers, known, "tier")
    if not select_cases(args.cases, study_types=args.study_types, tiers=args.tiers):  # an unknown case id is refused there, with the ids
        raise NotFoundError("the selection leaves no benchmark case to run: none of the cases given is of the study types and tiers given",
                            code="no_case_selected", hint="verify.list shows the study type and the tier of every case")
    if args.reuse and args.name is None:
        raise InputError("reuse needs the name of the run to continue", code="reuse_needs_a_name",
                         hint="give name=...; verify.report lists the runs of this workspace")
    wanted = args.manufactured
    if wanted is None:
        wanted = "inhouse" in args.backends and args.cases is None and args.study_types is None
    name = args.name or datetime.now(UTC).strftime("run_%Y%m%dT%H%M%SZ")
    workdir = _runs_root(ctx) / name
    report = run_all(
        args.cases, backends=list(args.backends), levels=args.levels, workdir=workdir, integration=args.integration,
        threads=args.threads, max_nodes=args.max_nodes, timeout=args.solve_timeout, study_types=args.study_types,
        tiers=args.tiers, progress=ctx.progress, cancel=ctx.check_cancelled,
        device=args.device, reuse=args.reuse, manufactured=wanted,
    )
    pointer = _runs_root(ctx) / LAST_POINTER
    pointer.write_text(json.dumps({"run": name, "finished": report.finished}), encoding="utf-8")
    return _summary(report, name, workdir)


# ----------------------------------------------------------------------------------------- report
class ReportArgs(_Args):
    run: str | None = Field(None, pattern=RUN_NAME_PATTERN, description="name of a run's folder; default the last run")
    case: str | None = Field(None, description="a case id: also return that case's targets at the finest level solved")


class TargetRow(BaseModel):
    target: str
    variant: str
    level: str
    n_nodes: int | None
    value: float | None
    reference: float
    unit: str
    relative_error: float | None
    verdict: str = Field(description="pass, miss, not_run, or unconfirmed = no pass criterion")
    warn: bool
    reason: str | None = Field(None, description="why there is no value")


class ReportOutput(ReportSummary):
    earlier_runs: list[str] = Field(default_factory=list, description="other runs in the workspace, newest first")
    case_rows: list[TargetRow] | None = Field(None, description="targets of the case asked for")
    case_notes: list[str] | None = None


def _fit(out: ReportOutput, budget: int = ANSWER_BUDGET) -> ReportOutput:
    """Shrink a one-case answer to the budget: shorter reasons first, then passing rows go (misses always stay)."""
    def size() -> int:
        return len(out.model_dump_json())

    if size() <= budget or not out.case_rows:
        return out
    for row in out.case_rows:
        row.reason = _clip(row.reason, SHORT_TEXT_LIMIT)
    if size() > budget:
        passing = [r for r in out.case_rows if r.verdict == "pass" and not r.warn]
        out.case_rows = [r for r in out.case_rows if r not in passing]
        out.notes.append(f"{len(passing)} passing row(s) of the case left out to keep the answer small; "
                         "every row is in the report files")
    while size() > budget and len(out.case_rows) > 1:
        gone = [r for r in out.case_rows if r.verdict != "miss"] or out.case_rows
        out.case_rows.remove(gone[-1])
        if not out.notes or not out.notes[-1].startswith("more rows left out"):
            out.notes.append("more rows left out to keep the answer small; every row is in the report files")
    return out


def _run_names(root: Path) -> list[str]:
    if not root.is_dir():
        return []
    found = [p for p in root.iterdir() if p.is_dir() and (p / "report.json").is_file()]
    found.sort(key=lambda p: (p / "report.json").stat().st_mtime, reverse=True)
    return [p.name for p in found]


@command("verify.report", summary="Summary and file paths of the last verification run (or a named one); one case in detail on request.",
         input=ReportArgs, output=ReportOutput, tags=("verify",))
def report(ctx: Context, args: ReportArgs) -> ReportOutput:
    """Read-only. Returns how many targets passed, missed and did not run per variant, the worst misses, one line
    per case, and the paths of the JSON and Markdown reports. With ``case`` it adds that case's targets at the
    finest mesh level each variant solved, with the reason for every target that has no value."""
    from fea.verify.harness import LEVELS, load_report
    from fea.verify.harness_model import headline_results

    root = _runs_root(ctx)
    names = _run_names(root)
    name = args.run
    if name is None:
        pointer = root / LAST_POINTER
        if pointer.is_file():
            try:
                name = json.loads(pointer.read_text(encoding="utf-8")).get("run")
            except (ValueError, OSError):
                name = None
        if name not in names:
            name = names[0] if names else None
    if name is None or name not in names:
        raise NotFoundError("no verification report in this workspace" if args.run is None
                            else f"no verification run named '{args.run}'",
                            hint="run verify.run first" if not names else f"runs here: {', '.join(names[:RUNS_LISTED])}")
    if not re.match(RUN_NAME_PATTERN, name):
        raise InputError(f"'{name}' is not a run name")
    folder = root / name
    loaded = load_report(folder / "report.json")
    out = ReportOutput(**_summary(loaded, name, folder).model_dump(),
                       earlier_runs=[n for n in names if n != name][:RUNS_LISTED])
    if args.case is not None:
        case = loaded.case(args.case)
        if case is None:
            raise NotFoundError(f"run '{name}' has no case '{args.case}'",
                                hint=f"cases in it: {', '.join(c.id for c in loaded.cases)}")
        units = {t.name: t.unit for t in case.targets}
        rows: list[TargetRow] = []
        for variant in loaded.variants:
            _, results = headline_results(case, variant, list(LEVELS))
            rows += [TargetRow(target=r.target, variant=r.variant, level=r.level, n_nodes=r.n_nodes, value=r.value,
                               reference=r.reference, unit=units.get(r.target, ""), relative_error=r.relative_error,
                               verdict=r.verdict, warn=r.warn, reason=_clip(r.reason)) for r in results]
        out.case_rows = rows
        out.case_notes = [_clip(x) or "" for x in [*([case.reason] if case.reason else []), *case.harness_notes,
                                                    *sorted({line for r in case.runs for line in r.extensions})]]
        out.cases = [c for c in out.cases if c.id == args.case]  # the other cases are in the answer without 'case'
    return _fit(out)
