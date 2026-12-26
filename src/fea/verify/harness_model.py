"""The records of a verification run: per target, per solve, per case and the whole report, with its summary.

Everything here is plain data with stable keys (the JSON report is these models dumped). A number that is
not known is ``None``, never NaN, so the report is strict JSON.
"""

from __future__ import annotations

import math
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

#: Version of the report layout; raise it when a key changes meaning.
SCHEMA_VERSION = 1
#: How many of the worst misses the summary lists.
WORST_MISSES_LISTED = 10

#: unconfirmed = the target's reference is not confirmed, so its value is shown and judges nothing.
Verdict = Literal["pass", "miss", "not_run", "unconfirmed"]
#: ran = solved to the end; partial = stopped early with converged results; refused = the runner does not
#: support the study or is missing; failed = the runner raised an error while solving; skipped = the harness
#: did not start it (mesh over the node budget, mesh failed, an extension that cannot be applied).
RunStatus = Literal["ran", "partial", "refused", "failed", "skipped"]
MeshStatus = Literal["meshed", "failed", "over_budget"]
#: Codes of a run that was not started, or left nothing to read, because something is broken and not because an engine does
#: not support it.
BROKEN_CODES = ("runner_missing", "mesh_failed", "geometry_failed", "case_setup_failed", "extension_not_confirmed",
                "material_missing", "ccx_no_result")


def num(value: Any) -> float | None:
    """A finite float, or None for anything else."""
    try:
        x = float(value)
    except (TypeError, ValueError):
        return None
    return x if math.isfinite(x) else None


class _Record(BaseModel):
    model_config = ConfigDict(extra="forbid")


class TargetInfo(_Record):
    """One target of a case, as read at run time."""

    name: str
    quantity: str
    unit: str
    reference: float
    fail_band: float | None = None  # allowed absolute deviation, in ``unit``
    warn_band: float | None = None
    tolerance: str = ""  # the bands in words, e.g. "warn 5 %, fail 10 %"
    status: str = "confirmed"  # "unconfirmed" = not a pass criterion
    basis: str = ""
    extraction: str = ""  # kind of extraction rule
    citation: str = ""


class TargetResult(_Record):
    """One target on one mesh level from one variant (backend and integration preset)."""

    target: str
    level: str
    variant: str
    value: float | None = None
    reference: float
    error: float | None = None  # value - reference
    relative_error: float | None = None  # signed; None when the reference is zero or there is no value
    fail_band: float | None = None
    warn_band: float | None = None
    verdict: Verdict
    warn: bool = False  # passes, but outside the warn band
    reason: str | None = None  # why there is no value
    detail: str | None = None  # how the value was read, when there was a choice
    n_nodes: int | None = None
    wall_time: float | None = None  # seconds of the solve this value comes from


class MeshRecord(_Record):
    level: str
    status: MeshStatus
    size: float | None = None  # global element size asked for, m
    n_nodes: int | None = None
    n_elements: int | None = None
    h: float | None = None  # characteristic size (volume / elements)^(1/3), m
    mesh_id: str | None = None
    content_hash: str | None = None
    same_mesh_as: str | None = None  # an earlier level with the identical mesh
    seconds: float | None = None
    reason: str | None = None
    warnings: list[str] = Field(default_factory=list)


class RunRecord(_Record):
    """One solve: a mesh level through one variant."""

    level: str
    variant: str  # "inhouse:<preset>" or "ccx"
    backend: str
    integration: str | None = None
    status: RunStatus
    reason: str | None = None
    code: str | None = None
    n_nodes: int | None = None
    n_elements: int | None = None
    wall_time: float | None = None  # seconds in the runner; indicative only on a shared machine
    solver: str | None = None
    precision: str | None = None
    device: str | None = None
    threads: int | None = None
    reached: float | None = None  # how far a partial run came: ``reached_quantity`` says of what
    reached_quantity: str = "load factor"  # or "time", in s, for an event
    failed_checks: list[str] = Field(default_factory=list)  # the runner's own checks that failed
    extensions: list[str] = Field(default_factory=list)  # how each case extension was applied
    notes: list[str] = Field(default_factory=list)


class ConvergenceRecord(_Record):
    """One target across the mesh levels of one variant."""

    target: str
    variant: str
    levels: list[str]
    sizes: list[float]  # characteristic size per level, m, coarse to fine
    values: list[float]
    order_vs_reference: float | None = None  # slope of log|value - reference| against log h
    pairwise_vs_reference: list[float] = Field(default_factory=list)
    order_three_grid: float | None = None  # from the three values alone (no reference)
    convergence: str | None = None  # monotone, oscillatory, divergent, converged
    extrapolated: float | None = None  # Richardson value from the three grids
    extrapolated_relative_error: float | None = None  # of the extrapolated value against the reference
    fine_grid_band: float | None = None  # grid convergence index of the finest value, relative
    expected_order: float | None = None
    in_asymptotic_range: bool | None = None  # None = not judged
    note: str | None = None


class ParityRecord(_Record):
    """An in-house variant against CalculiX on the same mesh."""

    level: str
    variant: str
    against: str = "ccx"
    n_nodes: int | None = None
    fields: dict[str, float | None] = Field(default_factory=dict)  # field or spectrum -> largest relative difference
    scales: dict[str, float | None] = Field(default_factory=dict)  # field -> what its difference is divided by
    targets: dict[str, float | None] = Field(default_factory=dict)  # target -> relative difference of the two values
    worst_target: float | None = None
    note: str | None = None


class ManufacturedRecord(_Record):
    """One number of a manufactured solution (``fea.verify.harness_manufactured``): how fast the error of the in-house
    engine falls with the element size, or the error itself of a field the elements hold exactly."""

    name: str
    quantity: str  # plain words: what is measured
    verdict: Literal["pass", "miss", "not_run"]
    sizes: list[float] = Field(default_factory=list)  # characteristic element size per mesh, m, coarse to fine
    errors: list[float | None] = Field(default_factory=list)  # relative error per mesh; None = not finite
    value: float | None = None  # the observed order, or the largest relative error
    expected: float = 0.0  # the design order, or 0 for an exact field
    limit: float | None = None  # allowed deviation of ``value`` from ``expected``
    reason: str | None = None  # why there is no value
    seconds: float | None = None  # of the whole problem, which may have several records


class Counts(_Record):
    passed: int = 0
    missed: int = 0
    not_run: int = 0
    warned: int = 0  # among the passed
    total: int = 0


class CaseReport(_Record):
    id: str
    title: str
    study_type: str
    tier: str
    source: str = ""
    needs_ccx: bool = False
    status: Literal["ran", "not_run"] = "ran"
    reason: str | None = None  # why the whole case did not run
    targets_from: str = ""
    target_notes: list[str] = Field(default_factory=list)
    targets: list[TargetInfo] = Field(default_factory=list)
    extensions: list[str] = Field(default_factory=list)
    caveats: list[str] = Field(default_factory=list)  # the case builder's traps
    notes: list[str] = Field(default_factory=list)  # the case builder's notes
    harness_notes: list[str] = Field(default_factory=list)  # what the harness has to say about this run
    meshes: list[MeshRecord] = Field(default_factory=list)
    runs: list[RunRecord] = Field(default_factory=list)
    results: list[TargetResult] = Field(default_factory=list)
    convergence: list[ConvergenceRecord] = Field(default_factory=list)
    parity: list[ParityRecord] = Field(default_factory=list)
    headline: dict[str, Counts] = Field(default_factory=dict)  # variant -> counts at the finest level it ran
    headline_level: dict[str, str | None] = Field(default_factory=dict)  # variant -> that level
    versions: dict[str, str] = Field(default_factory=dict)  # mesher and solver versions seen in this case
    seconds: float | None = None
    finished: str = ""  # ISO 8601, UTC
    #: What the numbers depend on, by name (``fea.verify.harness_reuse``); a stored case is reused only when all match.
    made_with: dict[str, str] = Field(default_factory=dict)

    def result(self, target: str, level: str, variant: str) -> TargetResult | None:
        for r in self.results:
            if r.target == target and r.level == level and r.variant == variant:
                return r
        return None

    def variants(self) -> list[str]:
        seen: list[str] = []
        for r in self.runs:
            if r.variant not in seen:
                seen.append(r.variant)
        return seen


class Miss(_Record):
    case: str
    target: str
    variant: str
    level: str
    value: float | None = None
    reference: float
    unit: str = ""
    relative_error: float | None = None
    error: float | None = None
    fail_band: float | None = None
    band_ratio: float | None = None  # |error| / fail band: how many times the allowed deviation
    #: Size of the miss for ranking: |relative error|, or for a zero reference |error| over the largest
    #: reference of the case in the same unit. None when neither exists.
    severity: float | None = None


class CaseLine(_Record):
    id: str
    study_type: str
    n_targets: int
    status: str
    per_variant: dict[str, str] = Field(default_factory=dict)  # variant -> "pass/miss/not run @ level"
    worst_miss: str | None = None
    coarser_misses: dict[str, int] = Field(default_factory=dict)  # level -> targets some variant missed there,
    #                                                               on a mesh coarser than the one that counts


class NotRunLine(_Record):
    """Targets of one case that one variant has no value for, with the reason."""

    case: str
    variant: str
    level: str | None = None  # the level that counts for this variant; None when it solved none
    targets: int = 0
    reason: str = ""


class LevelLine(_Record):
    """A mesh level one variant was asked for and did not solve, while it solved another level of the case."""

    case: str
    level: str
    variant: str
    status: str
    reason: str = ""


class Summary(_Record):
    n_cases: int = 0
    n_targets: int = 0
    rule: str = ("each target is counted once per variant, at the finest mesh level that variant solved; "
                 "a target no level produced is 'not run'. Misses are ranked by |relative error| (for a zero "
                 "reference: |error| over the largest reference of the case in the same unit). A target whose "
                 "reference is unconfirmed is listed and not counted")
    per_variant: dict[str, Counts] = Field(default_factory=dict)
    by_level: dict[str, dict[str, Counts]] = Field(default_factory=dict)  # variant -> level -> every target there
    worst_misses: list[Miss] = Field(default_factory=list)
    not_run: list[NotRunLine] = Field(default_factory=list)  # every 'not run' of the headline counts, by cause
    unsolved_levels: list[LevelLine] = Field(default_factory=list)  # they only move the level that counts
    unconfirmed: list[str] = Field(default_factory=list)  # values read against an unconfirmed reference
    cases: list[CaseLine] = Field(default_factory=list)


class VerificationReport(_Record):
    schema_version: int = SCHEMA_VERSION
    date: str = ""  # local date of the run, YYYY-MM-DD
    started: str = ""  # ISO 8601, UTC
    finished: str = ""
    seconds: float | None = None
    backends: list[str] = Field(default_factory=list)
    variants: list[str] = Field(default_factory=list)
    integration: list[str] = Field(default_factory=list)  # in-house integration presets that were run
    integration_rules: dict[str, dict[str, int]] = Field(default_factory=dict)  # preset -> points per matrix
    levels: list[str] = Field(default_factory=list)
    max_nodes: int | None = None
    threads: int | None = None
    solve_timeout: float | None = None  # seconds one solve may take, whatever the engine
    device: str | None = None  # "cpu" or "gpu" when it was forced on every study; None = each study's own
    reused: list[str] = Field(default_factory=list)  # cases read back from an earlier run in the folder
    complete: bool = True  # False: the run was cancelled, or was still going when this was written
    targets_source: str = ""
    versions: dict[str, str] = Field(default_factory=dict)
    environment: dict[str, Any] = Field(default_factory=dict)
    notes: list[str] = Field(default_factory=list)
    cases: list[CaseReport] = Field(default_factory=list)
    #: Manufactured solutions of the in-house engine, when the run was asked for them. They are not targets: the counts
    #: of the summary leave them out. Empty = not asked for, which says nothing about them.
    manufactured: list[ManufacturedRecord] = Field(default_factory=list)
    summary: Summary = Field(default_factory=Summary)
    paths: dict[str, str] = Field(default_factory=dict)  # the two report files, relative to the report's folder

    def case(self, case_id: str) -> CaseReport | None:
        for c in self.cases:
            if c.id == case_id:
                return c
        return None


# ------------------------------------------------------------------------------------- summaries
def headline_results(case: CaseReport, variant: str, level_order: list[str]) -> tuple[str | None, list[TargetResult]]:
    """The results that count for a variant: those of the finest level it solved, else its not-run records."""
    solved = {r.level for r in case.runs if r.variant == variant and r.status in ("ran", "partial")}
    attempted = [r.level for r in case.runs if r.variant == variant]
    ranked = sorted(solved, key=level_order.index) if solved else []
    level = ranked[-1] if ranked else (sorted(attempted, key=level_order.index)[-1] if attempted else None)
    if level is None:
        return None, []
    return (level if ranked else None), [r for r in case.results if r.variant == variant and r.level == level]


def count(results: list[TargetResult]) -> Counts:
    """Passed, missed and not run; a value against an unconfirmed reference is none of them and is left out."""
    results = [r for r in results if r.verdict != "unconfirmed"]
    c = Counts(total=len(results))
    for r in results:
        if r.verdict == "pass":
            c.passed += 1
            c.warned += 1 if r.warn else 0
        elif r.verdict == "miss":
            c.missed += 1
        else:
            c.not_run += 1
    return c


def nothing_read(report: VerificationReport) -> bool:
    """Whether no variant has a value for any target that counts: such a run has no miss, and it is no pass."""
    return not any(c.passed or c.missed for c in report.summary.per_variant.values())


def _miss(case: CaseReport, r: TargetResult) -> Miss:
    info = next((t for t in case.targets if t.name == r.target), None)
    ratio = abs(r.error) / r.fail_band if r.error is not None and r.fail_band else None
    severity = abs(r.relative_error) if r.relative_error is not None else None
    if severity is None and r.error is not None and info is not None:
        scale = max((abs(t.reference) for t in case.targets if t.unit == info.unit), default=0.0)
        severity = abs(r.error) / scale if scale > 0.0 else None
    return Miss(case=case.id, target=r.target, variant=r.variant, level=r.level, value=r.value, reference=r.reference,
                unit=info.unit if info else "", relative_error=r.relative_error, error=r.error, fail_band=r.fail_band,
                band_ratio=num(ratio), severity=num(severity))


def _miss_rank(m: Miss) -> float:
    """Larger is worse; a miss with no size to rank by comes last."""
    return -1.0 if m.severity is None else m.severity


def miss_text(m: Miss) -> str:
    size = f"{100.0 * m.relative_error:+.3g} %" if m.relative_error is not None else (
        f"{m.error:+.3g} {m.unit}".strip() if m.error is not None else "no finite value")
    band = f", {m.band_ratio:.3g} x the band" if m.band_ratio is not None else ""
    return f"{m.case}.{m.target} [{m.variant}, {m.level}]: {size}{band}"


def summarize(cases: list[CaseReport], variants: list[str], level_order: list[str]) -> Summary:
    """Counts per variant at each case's finest solved level, the worst misses, one line per case."""
    summary = Summary(n_cases=len(cases), n_targets=sum(len(c.targets) for c in cases))
    totals = {v: Counts() for v in variants}
    levels = [x for x in level_order if any(r.level == x for c in cases for r in c.results)]
    by_level = {v: {x: Counts() for x in levels} for v in variants}
    misses: list[Miss] = []
    for case in cases:
        line = CaseLine(id=case.id, study_type=case.study_type, n_targets=len(case.targets), status=case.status)
        case_misses: list[Miss] = []
        n_judged = sum(t.status != "unconfirmed" for t in case.targets)
        case.headline, case.headline_level = {}, {}
        coarser: dict[str, set[str]] = {}
        for v in variants:
            level, results = headline_results(case, v, level_order)
            for x in levels:
                here = count([r for r in case.results if r.variant == v and r.level == x])
                for name in ("passed", "missed", "not_run", "warned", "total"):
                    setattr(by_level[v][x], name, getattr(by_level[v][x], name) + getattr(here, name))
                if x != level:
                    coarser.setdefault(x, set()).update(
                        r.target for r in case.results if r.variant == v and r.level == x and r.verdict == "miss")
            if not results:  # the variant never reached this case: every target is not run
                c = Counts(total=n_judged, not_run=n_judged)
            else:
                c = count(results)
            case.headline[v] = c
            case.headline_level[v] = level
            if level is None and n_judged:  # the variant solved no level: say why, level by level if they differ
                whys: list[str] = []
                for run in case.runs:
                    text = f"{run.status}: {run.reason}"
                    if run.variant == v and run.reason and text not in whys:
                        whys.append(text)
                summary.not_run.append(NotRunLine(
                    case=case.id, variant=v, targets=n_judged,
                    reason=" | ".join(whys) or case.reason or "this variant was not run for the case"))
            elif level is not None:
                causes: dict[str, int] = {}
                for r in results:
                    if r.verdict == "not_run":
                        causes[r.reason or "no reason recorded"] = causes.get(r.reason or "no reason recorded", 0) + 1
                summary.not_run += [NotRunLine(case=case.id, variant=v, level=level, targets=n, reason=why)
                                    for why, n in causes.items()]
                summary.unsolved_levels += [
                    LevelLine(case=case.id, level=r.level, variant=v, status=r.status, reason=r.reason or "")
                    for r in case.runs if r.variant == v and r.status not in ("ran", "partial")]
            summary.unconfirmed += [
                f"{case.id}.{r.target} [{v}, {r.level}]: " + (
                    f"no value: {r.reason}" if r.value is None else f"{r.value:.7g} against {r.reference:.7g}")
                for r in results if r.verdict == "unconfirmed"]
            for name in ("passed", "missed", "not_run", "warned", "total"):
                setattr(totals[v], name, getattr(totals[v], name) + getattr(c, name))
            where = f" @ {level}" if level else ""
            line.per_variant[v] = f"{c.passed}/{c.missed}/{c.not_run}{where}"
            case_misses += [_miss(case, r) for r in results if r.verdict == "miss"]
        if case_misses:
            line.worst_miss = miss_text(max(case_misses, key=_miss_rank))
        line.coarser_misses = {x: len(coarser[x]) for x in levels if coarser.get(x)}
        misses += case_misses
        summary.cases.append(line)
    summary.per_variant = totals
    summary.by_level = by_level
    summary.worst_misses = sorted(misses, key=_miss_rank, reverse=True)[:WORST_MISSES_LISTED]
    return summary
