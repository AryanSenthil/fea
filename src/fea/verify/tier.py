"""Run one verification tier unattended: ``python -m fea.verify.tier T0`` (or ``scripts/verify-tier.ps1 T0``).

T0 is meant for every commit, T1 for every night and T2 for every week; each holds the cases of the tiers below it.
The run writes into a folder of its own, ``<workspace>/verify/<date>_<tier>``, where ``fea verify report`` finds it:

* ``report.json`` and ``report.md``, as ``verify.run`` writes them, after every case;
* ``outcome.json``: the exit code in words, every miss, every solve that did not finish, and under ``partial_runs`` every
  solve that stopped on its way and left a result (which a limit load is read from, so it does not change the exit code);
* ``run.log``: the output of the run.

The solves run in a second process, which this one ends when the whole tier takes longer than ``--max-hours``: a
solve can hang in a library, where no time limit of the harness reaches it. ``--resume`` goes on with the newest
folder of the tier that did not finish; cases are read back only when nothing they depend on has changed.

Exit codes, for a scheduler:

* 0: every target that was read is inside its band, and no solve failed or left a target that counts without a value;
* 1: a target missed its band;
* 2: the command line is wrong;
* 3: no miss, but a solve, a mesh or a case failed, a solve ended without the value of a target, or no target at all
  was read, so something was not checked;
* 4: the run itself broke, or another run of the tier is still going in the folder to resume;
* 5: the tier was ended at its time limit.

Without ``--cases`` a run with the in-house engine also solves the manufactured solutions
(``fea.verify.harness_manufactured``, seconds); a rate or an error outside its limit counts as a miss.

A solve that an engine refuses because it does not support it, and a mesh above the node budget, are in the report
and do not change the exit code while other targets are read; ``outcome.json`` counts the targets that were read and
those that were not, and names the cases without any value. ``--known REPORT`` names an earlier ``report.json`` (several may be given): a miss
or a failure that is in it too, and has not grown, is listed as known and does not set exit code 1 or 3.
"""

from __future__ import annotations

import argparse
import json
import logging
import subprocess
import sys
import time
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import psutil

from fea.verify.harness_model import BROKEN_CODES, RunRecord, VerificationReport, count, headline_results

log = logging.getLogger(__name__)

EXIT_PASSED, EXIT_MISSED, EXIT_USAGE, EXIT_UNCHECKED, EXIT_BROKEN, EXIT_TIME = 0, 1, 2, 3, 4, 5
MEANING = {
    EXIT_PASSED: "every target that was read is inside its band, and no solve failed or left a target that counts without a value",
    EXIT_MISSED: "a target missed its band",
    EXIT_UNCHECKED: "no target missed, but a solve, a mesh or a case failed, or a target or all of them could not be read, so "
                    "something was not checked",
    EXIT_BROKEN: "the run itself broke; run.log says how",
    EXIT_TIME: "the tier was ended at its time limit; the report holds the cases that were done",
}
#: Hours after which a tier is ended. At least three times what it takes with both engines (``TIER_MINUTES`` in
#: ``fea.commands.verify``), so only a run that hangs meets it.
MAX_HOURS = {"T0": 1.0, "T1": 18.0, "T2": 20.0}
#: A known miss stays known while its deviation is at most this multiple of the earlier one.
KNOWN_MISS_GROWTH = 1.05
OUTCOME_NAME, LOG_NAME, RUNNING_NAME = "outcome.json", "run.log", "running.json"
#: How long the processes of a tier that is ended get to leave, in seconds.
KILL_WAIT_S = 20.0


# ----------------------------------------------------------------------------------------- the verdict
def _misses(report: VerificationReport, levels: Sequence[str]) -> dict[str, float | None]:
    """Every miss at the level that counts, with its deviation in units of the band."""
    out: dict[str, float | None] = {}
    for case in report.cases:
        for variant in case.variants():
            for r in headline_results(case, variant, list(levels))[1]:
                if r.verdict == "miss":
                    out[f"{case.id}.{r.target} [{variant}, {r.level}]"] = (
                        abs(r.error) / r.fail_band if r.error is not None and r.fail_band else None)
    for m in report.manufactured:
        if m.verdict == "miss":
            out[f"manufactured.{m.name}"] = None if m.value is None or not m.limit else abs(m.value - m.expected) / m.limit
    return out


def _failures(report: VerificationReport, levels: Sequence[str]) -> dict[str, str]:
    """Every solve that did not finish although the engine was to do it, and every target that the solve which counts for
    it left without a value (a run that stopped before the state the target reads, a field that is not there)."""
    out = {f"manufactured.{m.name}": m.reason or "not run" for m in report.manufactured if m.verdict == "not_run"}
    for case in report.cases:
        for variant in case.variants():
            level, results = headline_results(case, variant, list(levels))
            if level is not None:
                out |= {f"{case.id}.{r.target} [{variant}, {level}]": r.reason or "no value" for r in results if r.verdict == "not_run"}
        for r in case.runs:
            if r.status == "failed" or r.code in BROKEN_CODES:
                out[f"{case.id} [{r.variant}, {r.level}]"] = r.reason or r.status
    return out


def _how_far(run: RunRecord) -> str:
    """How far a run came that stopped: the load factor, or the time of an event. A load factor below 1 is never rounded up to 1."""
    if run.reached is None:
        return ""
    if run.reached_quantity == "time":
        return f"reached {run.reached:.6g} s; "
    digits = next((n for n in range(4, 17) if run.reached >= 1.0 or float(f"{run.reached:.{n}g}") < 1.0), 17)
    return f"reached {run.reached_quantity} {run.reached:.{digits}g}; "


def _partial(report: VerificationReport) -> list[str]:
    """Every solve that stopped before the full load or the end time, how far it came, and why. It is no fault by itself (a
    limit load is read from such a run); a target it leaves without a value is in ``_failures``."""
    return [f"{case.id} [{r.variant}, {r.level}]: " + _how_far(r) + (r.reason or "no reason was given")
            for case in report.cases for r in case.runs if r.status == "partial"]


def _read(report: VerificationReport, levels: Sequence[str]) -> tuple[int, int, list[str]]:
    """Targets with and without a value at the level that counts, over every variant, and the cases without any value. A
    target whose reference is not confirmed judges nothing and is in neither number, as in the summary of the report."""
    read = not_run = 0
    empty = []
    for case in report.cases:
        results = [r for v in case.variants() for r in headline_results(case, v, list(levels))[1]]
        counted = count(results)
        read, not_run = read + counted.passed + counted.missed, not_run + counted.not_run
        if all(r.value is None and r.verdict != "miss" for r in results):  # a value that is not finite is a miss
            empty.append(case.id)
    return read, not_run, empty


def judge_report(report: VerificationReport, known: Sequence[VerificationReport] = ()) -> dict[str, Any]:
    """The exit code of a finished run and what led to it. ``known``: earlier reports whose misses are accepted."""
    from fea.verify.harness import LEVELS

    before: dict[str, float | None] = {}
    failed_before: set[str] = set()
    for old in known:
        before |= _misses(old, LEVELS)
        failed_before |= set(_failures(old, LEVELS))
    misses, known_lines = [], []
    for name, size in _misses(report, LEVELS).items():
        text = f"{name}: " + ("no finite value" if size is None else f"{size:.3g} x the band")
        old = before.get(name)
        accepted = old is not None and size is not None and size <= KNOWN_MISS_GROWTH * old
        (known_lines if accepted else misses).append(text)
    unchecked = []
    for name, why in _failures(report, LEVELS).items():
        (known_lines if name in failed_before else unchecked).append(f"{name}: {why}")
    if not report.complete:
        unchecked.append("the run did not reach its last case")
    read, not_run, empty = _read(report, LEVELS)
    if not read:
        unchecked.append("no target of any case was read; report.md says why")
    code = EXIT_MISSED if misses else EXIT_UNCHECKED if unchecked else EXIT_PASSED
    return {"exit_code": code, "misses": misses, "not_checked": unchecked, "known": known_lines,
            "targets_read": read, "targets_not_run": not_run, "cases_without_a_value": empty,
            "partial_runs": _partial(report), "manufactured_read": sum(m.verdict != "not_run" for m in report.manufactured)}


# ----------------------------------------------------------------------------------------- the folder
def _alive(folder: Path) -> bool:
    """Whether the process that wrote ``running.json`` still runs (a number that Windows gave to another does not count)."""
    try:
        who = json.loads((folder / RUNNING_NAME).read_text(encoding="utf-8"))
        return abs(psutil.Process(int(who["pid"])).create_time() - float(who["started"])) < 1.0
    except (OSError, ValueError, KeyError, TypeError, psutil.Error):
        return False


def new_folder(out: Path, tier: str) -> Path:
    """``<out>/<date>_<tier>``, with a number behind it when that day has one already."""
    name = f"{datetime.now():%Y-%m-%d}_{tier}"
    for n in range(1, 1000):
        folder = out / (name if n == 1 else f"{name}_{n}")
        try:
            folder.mkdir(parents=True)
        except FileExistsError:
            continue
        return folder
    raise OSError(f"no free folder name for {name}")


def unfinished_folder(out: Path, tier: str) -> Path | None:
    """The newest folder of the tier when its run did not reach the last case, else None."""
    found = [p for p in out.glob(f"????-??-??_{tier}*") if p.is_dir() and p.name[11:].split("_")[0] == tier]
    if not found:
        return None
    newest = max(found, key=lambda p: (p.name[:10], int(p.name.split("_")[2]) if p.name.count("_") == 2 else 1))
    try:
        return None if _load(newest).complete else newest
    except (OSError, ValueError):
        return newest


def _load(folder: Path) -> VerificationReport:
    return VerificationReport.model_validate_json((folder / "report.json").read_text(encoding="utf-8"))


# ----------------------------------------------------------------------------------------- the two processes
def _solve(args: argparse.Namespace) -> int:
    """The inner process: the harness on the cases of the tier."""
    from fea.core.config import apply_runtime_env
    from fea.verify.cases import cases_for_tier
    from fea.verify.harness import DEFAULT_MAX_NODES, run_all

    apply_runtime_env()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    cases = [c.id for c in cases_for_tier(args.tier)]
    if args.cases:
        cases = [c for c in cases if c in args.cases]
    manufactured = args.manufactured if args.manufactured is not None else not args.cases and "inhouse" in args.backends
    run_all(cases, workdir=args.folder, backends=args.backends, levels=args.levels, threads=args.threads,
            max_nodes=args.max_nodes or DEFAULT_MAX_NODES, timeout=args.solve_timeout, device=args.device, reuse=args.resume,
            manufactured=manufactured,
            progress=lambda fraction, text: print(f"{100 * fraction:3.0f} % {text}", flush=True))
    return EXIT_PASSED


def run_tier(args: argparse.Namespace, command: Sequence[str]) -> tuple[Path | None, dict[str, Any]]:
    """Run ``command`` (the inner process) for a tier and judge the report it leaves. Returns the folder and the outcome."""
    from fea.commands.verify import LAST_POINTER
    from fea.engine.winjob import JobObject, spawn_in_job

    known = [VerificationReport.model_validate_json(p.read_text(encoding="utf-8")) for p in args.known]
    folder = unfinished_folder(args.out, args.tier) if args.resume else None
    if folder is not None and _alive(folder):
        return folder, {"exit_code": EXIT_BROKEN, "meaning": "a run of this tier is still going in this folder"}
    folder = folder or new_folder(args.out, args.tier)
    print(f"tier {args.tier} in {folder}", flush=True)
    me = psutil.Process()
    (folder / RUNNING_NAME).write_text(json.dumps({"pid": me.pid, "started": me.create_time()}), encoding="utf-8")
    # what an earlier attempt left must not be taken for the report of this one
    (folder / "report.json").unlink(missing_ok=True)
    started, t0 = datetime.now(UTC), time.perf_counter()
    in_time = True
    try:
        # the job holds everything the run starts (a mesher, CalculiX, solver workers): they end with this process too
        with (folder / LOG_NAME).open("a", encoding="utf-8") as output, JobObject() as job:
            process = spawn_in_job([*command, "--folder", str(folder)], job, stdin=subprocess.DEVNULL, stdout=output,
                                   stderr=subprocess.STDOUT)
            try:
                code = process.wait(timeout=3600.0 * args.max_hours)
            except subprocess.TimeoutExpired:
                in_time, code = False, EXIT_TIME
            finally:
                job.terminate(timeout=KILL_WAIT_S)
    finally:
        (folder / RUNNING_NAME).unlink(missing_ok=True)
    try:
        report = _load(folder)
        outcome = judge_report(report, known)
    except (OSError, ValueError):
        report, outcome = None, {"misses": [], "not_checked": ["no report was written"], "known": [],
                           "targets_read": 0, "targets_not_run": 0, "cases_without_a_value": [], "partial_runs": [], "manufactured_read": 0}
    if not in_time:
        outcome["exit_code"] = EXIT_TIME
    elif code != 0 or report is None:
        outcome["exit_code"] = EXIT_BROKEN
    outcome = {"tier": args.tier, "exit_code": outcome["exit_code"], "meaning": MEANING[outcome["exit_code"]],
               "started": started.isoformat(timespec="seconds"), "seconds": round(time.perf_counter() - t0, 1),
               "cases_done": len(report.cases) if report else 0, "targets_read": outcome["targets_read"],
               "targets_not_run": outcome["targets_not_run"], "cases_without_a_value": outcome["cases_without_a_value"],
               "partial_runs": outcome["partial_runs"], "manufactured_read": outcome["manufactured_read"], "misses": outcome["misses"],
               "not_checked": outcome["not_checked"], "known": outcome["known"]}
    (folder / OUTCOME_NAME).write_text(json.dumps(outcome, indent=1), encoding="utf-8")
    if report is not None:  # verify.report shows this run as the last one
        (args.out / LAST_POINTER).write_text(json.dumps({"run": folder.name, "finished": report.finished}), encoding="utf-8")
    return folder, outcome


# ----------------------------------------------------------------------------------------- command line
def _positive(text: str) -> float:
    value = float(text)
    if not 0.0 < value < float("inf"):
        raise argparse.ArgumentTypeError("give a number above zero")
    return value


def _count(text: str) -> int:
    value = int(text)
    if value < 1:
        raise argparse.ArgumentTypeError("give a whole number of at least 1")
    return value


def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="fea.verify.tier", formatter_class=argparse.RawDescriptionHelpFormatter,
                                description="Run one verification tier unattended.", epilog=__doc__.partition("Exit codes")[2])
    p.add_argument("tier", choices=("T0", "T1", "T2"), help="T0 per commit, T1 nightly, T2 weekly; each holds the ones below")
    p.add_argument("--out", type=Path, help="folder that gets the dated folder; default <workspace>/verify")
    p.add_argument("--max-hours", type=_positive, help=f"end the whole tier after this long; default {MAX_HOURS}")
    p.add_argument("--solve-timeout", type=_positive, default=3600.0, help="seconds one solve may take; default 3600")
    p.add_argument("--known", type=Path, action="append", default=[], help="an earlier report.json whose misses are accepted")
    p.add_argument("--resume", action="store_true", help="go on with the newest folder of this tier if it did not finish")
    p.add_argument("--backends", nargs="+", choices=("inhouse", "ccx"), default=["inhouse", "ccx"], help="default both")
    p.add_argument("--levels", nargs="+", choices=("coarse", "medium", "fine"), help="mesh levels; default all three")
    p.add_argument("--cases", nargs="+", help="only these cases of the tier")
    p.add_argument("--max-nodes", type=_count, help="a mesh with more nodes is not solved; default 300000")
    p.add_argument("--threads", type=_count, help="threads per solve; default the machine setting")
    p.add_argument("--device", choices=("cpu", "gpu"), help="force the in-house solvers onto it; default as each case asks")
    p.add_argument("--manufactured", action=argparse.BooleanOptionalAction,
                   help="solve the manufactured solutions too; default yes with the in-house engine, no with --cases")
    p.add_argument("--folder", type=Path, help=argparse.SUPPRESS)  # set for the inner process
    return p


def main(argv: Sequence[str] | None = None) -> int:
    given = list(sys.argv[1:] if argv is None else argv)
    p = parser()
    args = p.parse_args(given)
    if args.folder is not None:
        return _solve(args)
    from fea.core.config import settings
    from fea.verify.cases import cases_for_tier

    outside = sorted(set(args.cases or ()) - {c.id for c in cases_for_tier(args.tier)})
    if outside:
        p.error(f"tier {args.tier} has no case {', '.join(outside)}")
    if args.manufactured and "inhouse" not in args.backends:
        p.error("--manufactured needs the in-house engine in --backends")
    missing = [str(k) for k in args.known if not k.is_file()]
    if missing:
        p.error(f"no report at {', '.join(missing)}")
    args.out = (args.out or settings().workspace / "verify").absolute()
    args.max_hours = args.max_hours or MAX_HOURS[args.tier]
    folder, outcome = run_tier(args, [sys.executable, "-m", "fea.verify.tier", *given])
    for title, key in (("missed", "misses"), ("not checked", "not_checked"), ("known", "known"),
                       ("no value", "cases_without_a_value"), ("stopped on its way", "partial_runs")):
        for line in outcome.get(key, ()):
            print(f"{title}: {line}")
    print(f"exit code {outcome['exit_code']}: {outcome['meaning']}\nreport: {folder / 'report.md'}")
    return outcome["exit_code"]


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception:  # an unhandled error would end with code 1, which means a miss here
        logging.basicConfig()
        log.exception("the tier could not be run")
        sys.exit(EXIT_BROKEN)
