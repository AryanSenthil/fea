"""Write a verification report as JSON (the records, stable keys) and as Markdown (tables for reading)."""

from __future__ import annotations

import re
import tempfile
from pathlib import Path
from typing import Any

from pydantic import BaseModel

from fea.verify.harness_model import CaseReport, Counts, Miss, TargetResult, VerificationReport, nothing_read

JSON_NAME = "report.json"
MARKDOWN_NAME = "report.md"
#: Significant digits of values in the Markdown tables (the JSON keeps full precision).
VALUE_DIGITS = 7
#: Longest reason or note printed in a Markdown table cell.
CELL_LIMIT = 300
#: A full path that no known folder covers: a drive, a network share, or a home folder of another system.
OTHER_PATH = re.compile(r"""(?<![A-Za-z0-9])(?:[A-Za-z]:[\\/](?![\\/]{2})|(?<![.>])\\{2,4}(?=[^\\\s]+\\)|/(?:home|Users)/)[^\s"'<>|;,()]*""")


# ------------------------------------------------------------------------------------- no paths of a machine
def _known_folders(folder: Path) -> list[tuple[re.Pattern[str], str]]:
    from fea.core.config import settings

    s = settings()
    names = {Path.home(): "<user folder>", Path(tempfile.gettempdir()): "<temporary folder>",
             s.oracle_env: "<oracle environment>", s.workspace: "<workspace>", s.root: "<project folder>", folder: "."}
    out = []
    for path, name in sorted(names.items(), key=lambda item: -len(str(item[0]))):
        for p in dict.fromkeys((path.absolute(), path.resolve())):
            parts = [re.escape(x) for x in re.split(r"[\\/]+", str(p)) if x]
            start = r"[\\/]+" if str(p).startswith(("/", "\\")) else ""
            out.append((re.compile(start + r"[\\/]+".join(parts) + r"(?![\w-])", re.IGNORECASE), name))
    return out


def _portable_text(text: str, known: list[tuple[re.Pattern[str], str]]) -> str:
    if "/" not in text and "\\" not in text:
        return text
    for pattern, name in known:
        text = pattern.sub(lambda _, name=name: name, text)
    return OTHER_PATH.sub(lambda m: "<path>/" + re.split(r"[\\/]", m.group().rstrip("\\/"))[-1], text)


def portable[T: BaseModel](record: T, folder: str | Path) -> T:
    """A copy of a report or a case without a path of this machine: files in ``folder`` are named relative to it
    ("./runs/..."), the project, workspace, temporary and user folders by a word, any other file by its name."""
    known = _known_folders(Path(folder))

    def walk(value: Any) -> Any:
        if isinstance(value, str):
            return _portable_text(value, known)
        if isinstance(value, dict):
            return {k: walk(v) for k, v in value.items()}
        return [walk(v) for v in value] if isinstance(value, (list, tuple)) else value

    return type(record).model_validate(walk(record.model_dump()))


def _g(value: float | None, digits: int = VALUE_DIGITS) -> str:
    return "-" if value is None else f"{value:.{digits}g}"


def _pct(value: float | None) -> str:
    return "-" if value is None else f"{100.0 * value:+.3g} %"


def _cell(text: str | None) -> str:
    line = " ".join((text or "").split()).replace("|", "/")
    return line if len(line) <= CELL_LIMIT else line[: CELL_LIMIT - 3] + "..."


def _table(header: list[str], rows: list[list[str]]) -> list[str]:
    out = ["| " + " | ".join(header) + " |", "|" + "|".join(" --- " for _ in header) + "|"]
    out += ["| " + " | ".join(row) + " |" for row in rows]
    return [*out, ""]


def verdict_text(r: TargetResult | None) -> str:
    if r is None:
        return "-"
    if r.verdict == "unconfirmed":
        return "no verdict"
    if r.verdict == "pass":
        return "pass (warn)" if r.warn else "pass"
    return "MISS" if r.verdict == "miss" else "not run"


def _result_cell(r: TargetResult | None) -> str:
    if r is None:
        return "-"
    if r.value is None:
        return "MISS (no finite value)" if r.verdict == "miss" else "not run"
    size = _pct(r.relative_error) if r.relative_error is not None else f"{_g(r.error, 3)} abs"
    return f"{_g(r.value)} ({size}) {verdict_text(r)}"


def _counts_row(name: str, c: Counts) -> list[str]:
    return [name, str(c.total), str(c.passed), str(c.warned), str(c.missed), str(c.not_run)]


def _miss_row(i: int, m: Miss) -> list[str]:
    size = _pct(m.relative_error) if m.relative_error is not None else f"{_g(m.error, 3)} {m.unit}"
    return [str(i), f"{m.case}.{m.target}", m.variant, m.level, _g(m.value), f"{_g(m.reference)} {m.unit}", size,
            _g(m.fail_band, 3), _g(m.band_ratio, 3)]


def summary_lines(report: VerificationReport, worst: int = 5) -> list[str]:
    """The summary tables: targets passed, missed and not run per variant, and the worst misses."""
    s = report.summary
    out = _table(["Variant", "Targets", "Pass", "of which warn", "Miss", "Not run"],
                 [_counts_row(name, c) for name, c in s.per_variant.items()])
    out.append(f"Counting rule: {s.rule}.")
    out.append("")
    if s.worst_misses:
        out.append(f"Worst {min(worst, len(s.worst_misses))} misses:")
        out.append("")
        out += _table(["#", "Case.target", "Variant", "Level", "Value", "Reference", "Error", "Fail band", "x band"],
                      [_miss_row(i, m) for i, m in enumerate(s.worst_misses[:worst], start=1)])
    elif nothing_read(report):
        out += ["**No target was read, so nothing was compared with a reference.**", ""]
    else:
        left = sum(c.not_run for c in s.per_variant.values())
        out += ["No target missed." if not left else f"No target that was read missed; {left} were not run.", ""]
    return out


def _not_run_lines(report: VerificationReport) -> list[str]:
    """What has no value and why, merged over the variants that share a reason. A case no variant could run waits."""
    lines = report.summary.not_run
    if not lines:
        return []
    merged: dict[tuple[str, str, int], list[str]] = {}
    for x in lines:
        merged.setdefault((x.case, x.reason, x.targets), []).append(x.variant)
    waiting = {c.id for c in report.summary.cases if c.status == "not_run"}
    out = ["## Not run", "", "Targets with no value at the level that counts, and why. 'Waiting' marks a case that no "
           "variant could run at any level.", ""]
    out += _table(["Case", "Variants", "Targets", "Waiting", "Reason"],
                  [[case, ", ".join(variants), str(n), "yes" if case in waiting else "-", _cell(reason)]
                   for (case, reason, n), variants in merged.items()])
    return out


def _unsolved_level_lines(report: VerificationReport) -> list[str]:
    lines = report.summary.unsolved_levels
    if not lines:
        return []
    merged: dict[tuple[str, str, str], list[str]] = {}
    for x in lines:
        merged.setdefault((x.case, x.level, f"{x.status}: {x.reason}"), []).append(x.variant)
    return ["## Mesh levels not solved", "", "Levels a variant was asked for and has no result on, while another level "
            "of the case was solved. The counts above use the finest level that was solved.", "",
            *_table(["Case", "Level", "Variants", "Reason"],
                    [[case, level, ", ".join(variants), _cell(reason)] for (case, level, reason), variants in merged.items()])]


def _unconfirmed_lines(report: VerificationReport) -> list[str]:
    lines = report.summary.unconfirmed
    return ["## Unconfirmed references", "", "Values read against a reference that is not confirmed. They are not "
            "counted as a pass or a miss.", "", *[f"- {_cell(x)}" for x in lines], ""] if lines else []


def _manufactured_lines(report: VerificationReport) -> list[str]:
    if not report.manufactured:
        return []
    rows = []
    for r in report.manufactured:
        asked = "-" if r.limit is None else f"{r.expected:g} within {r.limit:g}" if r.expected else f"at most {r.limit:g}"
        verdict = {"pass": "pass", "miss": "MISS"}.get(r.verdict, "not run") + (f": {r.reason}" if r.reason else "")
        rows.append([r.name, r.quantity, " > ".join(_g(h, 3) for h in r.sizes) or "-",
                     " > ".join("not finite" if e is None else _g(e, 3) for e in r.errors) or "-", _g(r.value, 4), asked,
                     _cell(verdict)])
    return ["## Manufactured solutions", "", "Problems with a chosen exact solution on boxes, solved by the in-house engine: "
            "the rate at which the error falls with the element size, or the error of a field the elements hold exactly. "
            "They are not targets and are not in the counts above.", "",
            *_table(["Name", "What", "Element sizes [m]", "Relative errors", "Value", "Asked", "Verdict"], rows)]


def _case_section(case: CaseReport, variants: list[str]) -> list[str]:
    out = [f"### {case.id}: {case.title}", ""]
    out.append(f"{case.study_type}, tier {case.tier}. Source: {case.source}. Targets read from {case.targets_from}.")
    if case.status == "not_run":
        out.append(f"**Not run:** {_cell(case.reason)}")
    out.append("")
    for line in case.target_notes:
        out.append(f"- Target note: {_cell(line)}")
    for line in case.extensions:
        out.append(f"- Needs: {line} (applied by the harness; see the runs below for how)")
    if case.target_notes or case.extensions:
        out.append("")

    if case.meshes:
        out += _table(["Level", "Size asked [m]", "Nodes", "Elements", "h [m]", "Mesh [s]", "Status"],
                      [[m.level, _g(m.size, 4), str(m.n_nodes or "-"), str(m.n_elements or "-"), _g(m.h, 4),
                        _g(m.seconds, 3),
                        _cell(m.status + (f": {m.reason}" if m.reason else "")
                              + (f"; identical to {m.same_mesh_as}" if m.same_mesh_as else ""))]
                       for m in case.meshes])

    rows = []
    for r in case.runs:
        what = "; ".join(x for x in [r.reason, *r.notes] if x)
        rows.append([r.level, r.variant, r.status, _g(r.wall_time, 3), r.solver or "-", r.device or "-",
                     str(r.threads or "-"), _cell(what)])
    out += _table(["Level", "Variant", "Status", "Solve [s]", "Solver", "Device", "Threads", "Reason / notes"], rows)

    how = sorted({line for r in case.runs for line in r.extensions})
    if how:
        out.append("How the extensions were applied:")
        out += [f"- {_cell(line)}" for line in how]
        out.append("")

    present = [v for v in variants if any(r.variant == v for r in case.results)]
    levels = [m.level for m in case.meshes] or sorted({r.level for r in case.results})
    rows = []
    for t in case.targets:
        for i, level in enumerate(levels):
            cells = [_result_cell(case.result(t.name, level, v)) for v in present]
            nodes = next((m.n_nodes for m in case.meshes if m.level == level), None)
            rows.append([t.name if i == 0 else "", f"{_g(t.reference)} {t.unit}" if i == 0 else "",
                         t.tolerance if i == 0 else "", level, str(nodes or "-"), *cells])
    out += _table(["Target", "Reference", "Tolerance", "Level", "Nodes", *present], rows)

    reasons = sorted({f"{r.target} [{r.variant}, {r.level}]: {r.reason}" for r in case.results
                      if r.reason and r.value is None and not r.reason.startswith(("skipped", "refused", "failed"))})
    if reasons:
        out.append("Targets with no value from a run that solved:")
        out += [f"- {_cell(line)}" for line in reasons]
        out.append("")
    how_read: dict[str, list[str]] = {}
    for r in case.results:
        if r.detail:
            how_read.setdefault(f"{r.target}: {r.detail}", []).append(f"{r.variant} {r.level}")
    if how_read:
        out.append("How some values were read:")
        out += [f"- {_cell(line)} [{_cell(', '.join(where))}]" for line, where in sorted(how_read.items())]
        out.append("")

    measured = [c for c in case.convergence if c.order_vs_reference is not None or c.order_three_grid is not None]
    if measured:
        rows = []
        for c in measured:
            asym = "-" if c.in_asymptotic_range is None else ("yes" if c.in_asymptotic_range else "no")
            rows.append([c.target, c.variant, " > ".join(c.levels), _g(c.order_vs_reference, 3),
                         _g(c.order_three_grid, 3), _g(c.expected_order, 2), c.convergence or "-", asym,
                         _g(c.extrapolated), _pct(c.extrapolated_relative_error), _pct(c.fine_grid_band).lstrip("+"),
                         _cell(c.note)])
        from fea.verify.convergence import ORDER_TOLERANCE

        out.append("Convergence over the levels (h = (volume / elements)^(1/3); 'order vs reference' fits the error "
                   "against the reference, which only means something where the reference is exact for this "
                   "model; 'three grids' needs no reference; 'asymptotic' = monotone and the three-grid order "
                   f"within {ORDER_TOLERANCE:g} of the expected one):")
        out.append("")
        out += _table(["Target", "Variant", "Levels", "Order vs reference", "Order, three grids", "Expected",
                       "Type", "Asymptotic", "Extrapolated", "Extrapolated vs reference", "Fine-grid band", "Note"],
                      rows)
    unmeasured: dict[str, list[str]] = {}
    for c in case.convergence:
        if c not in measured:
            unmeasured.setdefault(c.note or "no order measured", []).append(f"{c.target} [{c.variant}]")
    if unmeasured:
        out.append("No convergence order for:")
        out += [f"- {_cell(', '.join(sorted(set(names))))}: {_cell(note)}" for note, names in unmeasured.items()]
        out.append("")

    if case.parity:
        names = sorted({k for p in case.parity for k in p.fields})
        rows = [[p.level, p.variant, str(p.n_nodes or "-"), *[_g(p.fields.get(k), 3) for k in names],
                 _g(p.worst_target, 3), _cell(p.note)] for p in case.parity]
        out.append("In-house against CalculiX on the same mesh: largest nodal difference over CalculiX's largest "
                   "value (temperature: over its range), largest relative difference of the spectra, and of the "
                   "target values:")
        out.append("")
        out += _table(["Level", "Variant", "Nodes", *names, "Worst target", "Note"], rows)

    failed = sorted({f"[{r.variant}, {r.level}] {line}" for r in case.runs for line in r.failed_checks})
    if failed:
        out.append("The runner's own checks that failed:")
        out += [f"- {_cell(line)}" for line in failed]
        out.append("")
    if case.harness_notes:
        out.append("Notes from the harness:")
        out += [f"- {_cell(line)}" for line in case.harness_notes]
        out.append("")
    if case.caveats or case.notes:
        out.append("Caveats from the case's builder:")
        out += [f"- {_cell(line)}" for line in [*case.caveats, *case.notes]]
        out.append("")
    return out


def markdown(report: VerificationReport) -> str:
    """The whole report as Markdown: summary on top, then one section per case."""
    s = report.summary
    out = [f"# Verification report, {report.date}", ""]
    out.append(f"{s.n_cases} benchmark case(s) with {s.n_targets} target(s), run through: {', '.join(report.variants)}. "
               f"Mesh levels: {', '.join(report.levels)}. A target outside its fail band is a miss; a solve that did "
               "not happen is 'not run' with its reason in the case's section.")
    if not report.complete:
        out += ["", "**This run did not finish.** It holds the cases that were done; the notes below say how many are missing."]
    out += ["", "## Summary", ""]
    out += summary_lines(report, worst=len(s.worst_misses))
    if s.by_level:
        out += ["Every mesh level counted on its own (a coarse mesh that misses is not hidden by a finer one that "
                "passes; a level that was not solved counts as not run):", ""]
        out += _table(["Variant", "Level", "Targets", "Pass", "of which warn", "Miss", "Not run"],
                      [[v, level, str(c.total), str(c.passed), str(c.warned), str(c.missed), str(c.not_run)]
                       for v, levels in s.by_level.items() for level, c in levels.items()])
    out += _not_run_lines(report)
    out += _unsolved_level_lines(report)
    out += _unconfirmed_lines(report)
    out += _manufactured_lines(report)
    out += ["## Cases", "", "Each variant column reads pass/miss/not run at the finest level that variant solved. "
            "'Missed on coarser meshes' counts the targets some variant missed on a level below that one.", ""]
    out += _table(["Case", "Type", "Targets", *report.variants, "Worst miss", "Missed on coarser meshes"],
                  [[c.id, c.study_type, str(c.n_targets), *[c.per_variant.get(v, "-") for v in report.variants],
                    _cell(c.worst_miss) or "-",
                    ", ".join(f"{level}: {n}" for level, n in c.coarser_misses.items()) or "-"] for c in s.cases])

    out += ["## Run settings", ""]
    out.append(f"- Date: {report.date} (started {report.started}, finished {report.finished}, {_g(report.seconds, 4)} s)")
    out.append(f"- Versions: {', '.join(f'{k} {v}' for k, v in report.versions.items()) or 'none recorded'}")
    for preset, rule in report.integration_rules.items():
        out.append(f"- In-house integration preset '{preset}': "
                   + ", ".join(f"{matrix} {points} points" for matrix, points in rule.items()))
    out.append(f"- Threads per solve: {report.threads}; node budget per mesh: {report.max_nodes}; "
               f"time limit per solve: {'none' if report.solve_timeout is None else f'{report.solve_timeout:.5g} s'}; "
               f"device: {report.device + ', forced on every study' if report.device else 'as each study asks'}")
    if report.reused:
        out.append(f"- Read back from an earlier run in this folder: {len(report.reused)} of {len(report.cases)} case(s) "
                   f"({', '.join(report.reused)}). Case, targets, settings, code and machine are those of this run.")
    out.append(f"- Targets and tolerances read at run time from: {report.targets_source}")
    out.append("- Machine: " + ", ".join(f"{k} {v}" for k, v in report.environment.items()))
    out += [f"- {line}" for line in report.notes]
    out += ["", "## Results by case", ""]
    for case in report.cases:
        out += _case_section(case, report.variants)
    return "\n".join(out).rstrip() + "\n"


def write_reports(report: VerificationReport, folder: str | Path) -> dict[str, str]:
    """Write ``report.json`` and ``report.md`` into ``folder``; returns their names relative to it.

    The files hold no path of this machine (``portable``), so that they can be committed and sent.
    """
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    paths = {"json": JSON_NAME, "markdown": MARKDOWN_NAME}
    report.paths = paths
    report = portable(report, folder)
    (folder / MARKDOWN_NAME).write_text(markdown(report), encoding="utf-8")
    (folder / JSON_NAME).write_text(report.model_dump_json(indent=1), encoding="utf-8")
    return paths
