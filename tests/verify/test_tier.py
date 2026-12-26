"""The unattended tier runner: exit codes, folders, the time limit, and one real run of the script on two small cases."""

from __future__ import annotations

import json
import subprocess
import sys
import textwrap
import time
from pathlib import Path

import psutil
import pytest

from fea.verify import tier
from fea.verify.harness_model import (
    CaseReport,
    MeshRecord,
    RunRecord,
    TargetInfo,
    TargetResult,
    VerificationReport,
)

ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "scripts" / "verify-tier.ps1"


def report(verdict="pass", error=0.0, *, status="ran", code=None, complete=True) -> VerificationReport:
    """One case, one target with a band of 1, solved on the coarse mesh; ``status`` is that of a second, finer level."""
    case = CaseReport(
        id="demo", title="Demo", study_type="static", tier="T0",
        targets=[TargetInfo(name="a", quantity="a", unit="Pa", reference=100.0, fail_band=1.0)],
        meshes=[MeshRecord(level="coarse", status="meshed")],
        runs=[RunRecord(level="coarse", variant="ccx", backend="ccx", status="ran"),
              RunRecord(level="medium", variant="ccx", backend="ccx", status=status, code=code, reason="why")],
        results=[TargetResult(target="a", level=level, variant="ccx", value=100.0 + error, reference=100.0, error=error,
                              fail_band=1.0, verdict=verdict)
                 for level in (("coarse", "medium") if status == "ran" else ("coarse",))])
    return VerificationReport(variants=["ccx"], levels=["coarse", "medium"], cases=[case], complete=complete)


# -------------------------------------------------------------------------------------------- the exit code
def test_the_exit_code_of_a_report():
    def code(*args, **kwargs):
        return tier.judge_report(report(*args, **kwargs))["exit_code"]

    assert code() == 0
    assert code("miss", 2.0) == 1
    assert code(status="failed", code="ccx_timeout") == 3
    assert code("miss", 2.0, status="failed") == 1  # a miss says more than a missing solve
    assert code(status="refused", code="not_supported") == 0  # an engine that says it cannot is no fault
    assert code(status="skipped", code="mesh_over_budget") == 0
    assert code(status="refused", code="runner_missing") == code(status="skipped", code="mesh_failed") == 3
    assert code(status="skipped", code="ccx_no_result") == 3  # CalculiX was started and left nothing
    assert code(complete=False) == 3
    assert set(tier.MEANING) == {0, 1, 3, 4, 5}


def test_a_run_that_read_no_target_is_no_pass():
    whole = tier.judge_report(report())
    assert (whole["targets_read"], whole["targets_not_run"], whole["cases_without_a_value"]) == (1, 0, [])
    nothing = report()
    case = nothing.cases[0]
    case.runs = [r.model_copy(update={"status": "skipped", "code": "mesh_over_budget"}) for r in case.runs]
    case.results = [r.model_copy(update={"value": None, "error": None, "verdict": "not_run"}) for r in case.results]
    said = tier.judge_report(nothing)
    assert said["exit_code"] == 3 and said["not_checked"] == ["no target of any case was read; report.md says why"]
    assert (said["targets_read"], said["targets_not_run"], said["cases_without_a_value"]) == (0, 1, ["demo"])
    assert tier.judge_report(nothing, [nothing])["exit_code"] == 3  # an earlier empty run excuses nothing
    assert tier.judge_report(VerificationReport())["exit_code"] == 3
    nothing.cases.append(report().cases[0])  # beside a case that was read it is told, and does not count
    said = tier.judge_report(nothing)
    assert said["exit_code"] == 0 and said["cases_without_a_value"] == ["demo"] and said["targets_read"] == 1


def test_a_value_against_an_unconfirmed_reference_is_no_target_that_was_read():
    shown = report()
    shown.cases[0].results = [r.model_copy(update={"verdict": "unconfirmed"}) for r in shown.cases[0].results]
    said = tier.judge_report(shown)
    assert said["exit_code"] == 3 and (said["targets_read"], said["targets_not_run"], said["cases_without_a_value"]) == (0, 0, [])
    shown.cases.append(report().cases[0])
    said = tier.judge_report(shown)
    assert said["exit_code"] == 0 and said["targets_read"] == 1


def test_a_target_that_a_solve_left_without_a_value_is_not_checked():
    """A run that stopped early, or a field that is not in the result: the solve that counts has no number for the target."""
    whole = report()
    case = whole.cases[0]
    case.targets.append(case.targets[0].model_copy(update={"name": "b"}))
    case.results += [r.model_copy(update={"target": "b", "value": None, "error": None, "verdict": "not_run",
                                          "reason": "the run stopped before its end"}) for r in case.results if r.level == "medium"]
    for status in ("partial", "ran"):
        case.runs[1].status = status
        said = tier.judge_report(whole)
        assert said["exit_code"] == 3 and said["not_checked"] == ["demo.b [ccx, medium]: the run stopped before its end"]
        assert (said["targets_read"], said["targets_not_run"]) == (1, 1)
    assert tier.judge_report(whole, [whole])["exit_code"] == 0  # accepted in an earlier report
    case.results[-1].level = "coarse"  # on a level that does not count it is shown in the report only
    assert tier.judge_report(whole)["exit_code"] == 0
    case.runs[1].status, case.results[-1].level = "partial", "medium"
    case.results[-1] = case.results[-1].model_copy(update={"value": 100.0, "error": 0.0, "verdict": "pass", "reason": None})
    assert tier.judge_report(whole)["exit_code"] == 0  # a limit load is read from a run that stops


def test_a_run_that_stopped_on_its_way_is_listed_and_no_fault_by_itself():
    whole = report()
    assert tier.judge_report(whole)["partial_runs"] == []
    run = whole.cases[0].runs[1]
    run.status, run.reached, run.reason = "partial", 0.75, "the increment fell below the minimum"
    said = tier.judge_report(whole)
    assert said["exit_code"] == 0 and said["not_checked"] == []
    assert said["partial_runs"] == ["demo [ccx, medium]: reached load factor 0.75; the increment fell below the minimum"]
    for reached, quantity, words in ((0.99996, "load factor", "reached load factor 0.99996;"), (0.9999999, "load factor", "reached load factor 0.9999999;"),
                                     (1.25, "load factor", "reached load factor 1.25;"), (5.2e-5, "time", "reached 5.2e-05 s;")):
        run.reached, run.reached_quantity = reached, quantity
        assert words in tier.judge_report(whole)["partial_runs"][0]
    run.reached = run.reason = None
    assert tier.judge_report(whole)["partial_runs"] == ["demo [ccx, medium]: no reason was given"]


def test_the_partial_runs_are_in_the_outcome_file(tmp_path):
    whole = report()
    whole.cases[0].runs[1].status = "partial"
    (tmp_path / "whole.json").write_text(whole.model_dump_json(), encoding="utf-8")
    folder, outcome = outcome_of(tmp_path, f"(folder / 'report.json').write_text(pathlib.Path({str(tmp_path / 'whole.json')!r}).read_text())")
    stored = json.loads((folder / "outcome.json").read_text(encoding="utf-8"))
    assert outcome["exit_code"] == 0 and stored == outcome and stored["partial_runs"] == ["demo [ccx, medium]: why"]


def test_a_known_miss_is_listed_and_a_new_or_larger_one_counts():
    old = report("miss", 2.0)
    same = tier.judge_report(report("miss", 2.0), [old])
    assert same["exit_code"] == 0 and same["misses"] == [] and same["known"] == ["demo.a [ccx, medium]: 2 x the band"]
    assert tier.judge_report(report("miss", 2.5), [old])["exit_code"] == 1  # it grew
    assert tier.judge_report(report("miss", 2.0), [report()])["exit_code"] == 1  # it passed before
    failed = report(status="failed", code="ccx_timeout")
    assert tier.judge_report(failed, [failed])["exit_code"] == 0 and tier.judge_report(failed, [old])["exit_code"] == 3


# ------------------------------------------------------------------------------------------------ folders
def test_folders_are_dated_and_only_an_unfinished_run_is_resumed(tmp_path):
    first = tier.new_folder(tmp_path, "T0")
    assert first.name == f"{time.strftime('%Y-%m-%d')}_T0"
    assert tier.unfinished_folder(tmp_path, "T0") == first and tier.unfinished_folder(tmp_path, "T1") is None
    second = tier.new_folder(tmp_path, "T0")
    assert second.name == f"{first.name}_2" and tier.unfinished_folder(tmp_path, "T0") == second
    tenth = tmp_path / f"{first.name}_10"
    tenth.mkdir()
    assert tier.unfinished_folder(tmp_path, "T0") == tenth
    (tenth / "report.json").write_text(report(complete=False).model_dump_json(), encoding="utf-8")
    assert tier.unfinished_folder(tmp_path, "T0") == tenth
    (tenth / "report.json").write_text(report().model_dump_json(), encoding="utf-8")
    assert tier.unfinished_folder(tmp_path, "T0") is None  # the newest finished: a new run gets a new folder


# --------------------------------------------------------------------------------- a stand-in for the solves
def outcome_of(tmp_path, body, *options, max_hours=1.0):
    """Run the tier with a small script in place of the inner process; it is called with ``--folder <folder>``."""
    script = tmp_path / "inner.py"
    script.write_text("import sys, time, pathlib, subprocess\nfolder = pathlib.Path(sys.argv[-1])\n" + textwrap.dedent(body),
                      encoding="utf-8")
    args = tier.parser().parse_args(["T0", *options])
    args.out, args.max_hours = tmp_path / "out", max_hours
    folder, outcome = tier.run_tier(args, [sys.executable, str(script)])
    return folder, outcome


def test_a_run_that_hangs_is_ended_with_everything_it_started(tmp_path):
    (tmp_path / "partial.json").write_text(report(complete=False).model_dump_json(), encoding="utf-8")
    started = time.perf_counter()
    folder, outcome = outcome_of(tmp_path, f"""
        child = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(120)"])
        (folder / "child.txt").write_text(str(child.pid))
        (folder / "report.json").write_text(pathlib.Path({str(tmp_path / 'partial.json')!r}).read_text())
        print("working", flush=True)
        time.sleep(120)
        """, max_hours=5.0 / 3600.0)
    assert time.perf_counter() - started < 60.0
    assert outcome["exit_code"] == 5 and outcome["cases_done"] == 1
    assert not psutil.pid_exists(int((folder / "child.txt").read_text()))
    assert json.loads((folder / "outcome.json").read_text(encoding="utf-8")) == outcome
    assert "working" in (folder / "run.log").read_text(encoding="utf-8") and not (folder / "running.json").exists()
    assert json.loads((tmp_path / "out" / "last.json").read_text(encoding="utf-8"))["run"] == folder.name


def test_a_run_that_breaks_is_no_pass(tmp_path):
    folder, outcome = outcome_of(tmp_path, "raise RuntimeError('boom')")
    assert outcome["exit_code"] == 4 and outcome["not_checked"] == ["no report was written"]
    assert "boom" in (folder / "run.log").read_text(encoding="utf-8") and not (tmp_path / "out" / "last.json").exists()
    # the report an earlier attempt left in the folder is not taken for one of this attempt
    (folder / "report.json").write_text(report(complete=False).model_dump_json(), encoding="utf-8")
    again, outcome = outcome_of(tmp_path, "raise RuntimeError('boom')", "--resume")
    assert again == folder and outcome["exit_code"] == 4 and outcome["cases_done"] == 0


def test_a_folder_in_use_is_left_alone(tmp_path):
    folder = tier.new_folder(tmp_path / "out", "T0")
    me = psutil.Process()
    running = folder / "running.json"
    running.write_text(json.dumps({"pid": me.pid, "started": me.create_time()}), encoding="utf-8")
    same, outcome = outcome_of(tmp_path, "raise AssertionError('two runs in one folder')", "--resume")
    assert same == folder and outcome["exit_code"] == 4 and "still going" in outcome["meaning"]
    assert running.is_file() and not (folder / "run.log").exists()
    running.write_text(json.dumps({"pid": me.pid, "started": me.create_time() - 100}), encoding="utf-8")  # a dead run's number
    assert not tier._alive(folder)


def test_a_wrong_command_line_ends_with_code_2(capsys, tmp_path):
    for wrong in ([], ["T3"], ["T0", "--max-hours", "0"], ["T0", "--cases", "nafems_le10"], ["T0", "--threads", "0"],
                  ["T0", "--known", str(tmp_path / "none.json")]):
        with pytest.raises(SystemExit) as stop:
            tier.main([*wrong, *(["--out", str(tmp_path / "out")] if wrong else [])])
        assert stop.value.code == 2
    assert "tier T0 has no case nafems_le10" in capsys.readouterr().err and not (tmp_path / "out").exists()


# --------------------------------------------------------------------------------------- the script, for real
def test_the_script_runs_two_small_cases_and_leaves_a_report(tmp_path):
    out = tmp_path / "with a space"
    done = subprocess.run(["powershell", "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", str(SCRIPT), "T0", "--cases",
                           "slab_1d_convection", "patch_uniaxial", "--levels", "coarse", "--backends", "inhouse",
                           "--threads", "2", "--out", str(out)], capture_output=True, text=True, timeout=600)
    assert done.returncode == 0, done.stdout + done.stderr
    (folder,) = [p for p in out.iterdir() if p.is_dir()]
    outcome = json.loads((folder / "outcome.json").read_text(encoding="utf-8"))
    assert outcome["exit_code"] == 0 and outcome["cases_done"] == 2 and outcome["misses"] == []
    written = VerificationReport.model_validate_json((folder / "report.json").read_text(encoding="utf-8"))
    assert written.complete and {c.id for c in written.cases} == {"slab_1d_convection", "patch_uniaxial"}
    for name in ("report.json", "report.md", "outcome.json"):
        text = (folder / name).read_text(encoding="utf-8")
        assert str(Path.home()).replace("\\", "\\\\") not in text and str(Path.home()) not in text


def test_a_node_budget_that_no_mesh_meets_is_no_pass(tmp_path, capsys):
    code = tier.main(["T0", "--cases", "patch_uniaxial", "--backends", "inhouse", "--levels", "coarse", "--device", "cpu", "--max-nodes", "1",
                      "--out", str(tmp_path)])
    (outcome,) = [json.loads(p.read_text(encoding="utf-8")) for p in tmp_path.glob("*/outcome.json")]
    assert code == outcome["exit_code"] == 3 and outcome["targets_read"] == 0 and outcome["targets_not_run"] > 0
    assert outcome["cases_without_a_value"] == ["patch_uniaxial"] and "no value: patch_uniaxial" in capsys.readouterr().out


def test_the_script_registers_nothing_and_passes_the_exit_code_on():
    text = SCRIPT.read_text(encoding="ascii")
    code = "\n".join(line for line in text.splitlines() if not line.startswith("#"))
    assert "schtasks" not in code.lower() and "scheduledtask" not in code.lower() and "exit $LASTEXITCODE" in code
    done = subprocess.run(["powershell", "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", str(SCRIPT), "T9"],
                          capture_output=True, text=True, timeout=300)
    assert done.returncode == 2 and "T9" in done.stderr
