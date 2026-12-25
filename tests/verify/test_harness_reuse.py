"""A stored case stands for a solve only when nothing it was made with has changed; and a solve ends at its time limit.

The solves are real (the two smallest cases, coarse, in-house) and counted, so 'read back' means 'not solved'.
"""

from __future__ import annotations

import json
import threading
import time

import pytest

import fea.verify.harness as harness
import fea.verify.harness_reuse as harness_reuse
from fea.core.errors import InputError, JobCancelled, SolverError
from fea.verify.cases import get_case
from fea.verify.harness import run_all, run_case
from fea.verify.harness_model import BROKEN_CODES, CaseReport
from fea.verify.harness_reuse import UNKNOWN, differences, fingerprint, read_stored, source_state

CASE = "slab_1d_convection"
THREADS = 2
SOURCE = "0123456789abcdef"


@pytest.fixture
def solves(monkeypatch):
    """The studies the in-house runner was given; the digest of the source is fixed (others may be editing it)."""
    seen = []
    real = harness._inhouse_runner

    def counted(mesh, study, materials, **kwargs):
        seen.append(study)
        return real(mesh, study, materials, **kwargs)

    monkeypatch.setitem(harness.DEFAULT_RUNNERS, "inhouse", counted)
    monkeypatch.setattr(harness, "source_state", lambda: SOURCE)
    return seen


def run(folder, cases=(CASE,), **changed):
    settings = {"backends": "inhouse", "levels": "coarse", "integration": "standard", "threads": THREADS, "reuse": True}
    return run_all(list(cases), workdir=folder, **{**settings, **changed})


# ------------------------------------------------------------------------------------------- what is reused
def test_an_unchanged_case_is_read_back_and_the_report_says_so(tmp_path, solves):
    first = run(tmp_path)
    assert len(solves) == 1 and first.reused == [] and first.cases[0].made_with["source"] == SOURCE
    again = run(tmp_path)
    assert len(solves) == 1 and again.reused == [CASE] and again.cases[0] == first.cases[0]
    assert any(f"finished {first.cases[0].finished}" in note for note in again.notes)
    assert "Read back from an earlier run in this folder: 1 of 1" in (tmp_path / "report.md").read_text(encoding="utf-8")
    fresh = run(tmp_path, reuse=False)  # nothing is read back unasked
    assert len(solves) == 2 and fresh.reused == []


@pytest.mark.parametrize(("changed", "said"), [
    ({"threads": 1}, "threads was 2 and is 1"),
    ({"max_nodes": 299_999}, "max_nodes was 300000 and is 299999"),
    ({"timeout": 1200.0}, "time limit was 3600.0 and is 1200.0"),
    ({"device": "cpu"}, "device was as each study asks and is cpu"),
    ({"integration": "full"}, "integration was standard and is full"),
    ({"levels": ("coarse", "medium")}, "levels was coarse and is coarse, medium"),
])
def test_a_changed_setting_is_solved_again(tmp_path, solves, changed, said):
    run(tmp_path)
    before = len(solves)
    again = run(tmp_path, **changed)
    assert len(solves) > before and again.reused == []
    assert any(note.startswith(f"case {CASE}: solved again") and said in note for note in again.notes), again.notes
    count = len(solves)
    assert run(tmp_path, **changed).reused == [CASE] and len(solves) == count  # and the new one is stored


def _new_material(case):
    study = case.study
    first = study.materials[0]
    material = first.material.model_copy(update={"conductivity": 60.0})
    return {"study": study.model_copy(update={"materials": [first.model_copy(update={"material": material})]})}


@pytest.mark.parametrize(("change", "said"), [
    (_new_material, "the definition of the case changed"),
    (lambda c: {"mesh": c.mesh.model_copy(update={"sizes": (0.9 * c.mesh.sizes[0], *c.mesh.sizes[1:])})},
     "the definition of the case changed"),
    (lambda c: {"study": c.study.model_copy(update={"solver": c.study.solver.model_copy(update={"tolerance": 1e-9})})},
     "the definition of the case changed"),
], ids=["material", "mesh", "solver"])
def test_a_changed_case_is_solved_again(tmp_path, solves, change, said):
    run(tmp_path)
    case = get_case(CASE)
    again = run(tmp_path, cases=[case.model_copy(update=change(case))])
    assert len(solves) == 2 and again.reused == [] and any(said in note for note in again.notes)


def test_a_changed_target_or_tolerance_is_judged_again(tmp_path, solves, monkeypatch):
    """The targets are those a run reads from the targets file, not those of the case module."""
    assert run(tmp_path).cases[0].headline["inhouse:standard"].passed == 4
    targets, source = harness._yaml_targets()
    wrong = targets[f"{CASE}.t_mid"]
    targets[f"{CASE}.t_mid"] = wrong.model_copy(update={"value": wrong.value + 5.0})
    monkeypatch.setattr(harness, "_yaml_targets", lambda: (targets, source))
    again = run(tmp_path)
    assert len(solves) == 2 and any("a target, its tolerance or how it is read changed" in n for n in again.notes)
    assert again.cases[0].headline["inhouse:standard"].missed == 1  # a read-back would have said four passed


def test_other_code_packages_or_machine_are_solved_again(tmp_path, solves, monkeypatch):
    run(tmp_path)
    monkeypatch.setattr(harness, "source_state", lambda: "fedcba9876543210")
    again = run(tmp_path)
    assert again.reused == [] and any("the source code of the engine changed" in n for n in again.notes)
    # the mesh made by the other code is not taken either
    assert {p.name for p in tmp_path.glob("ws_*")} == {"ws_01234567", "ws_fedcba98"}
    monkeypatch.setattr(harness_reuse, "_packages", lambda: "other")
    assert any("the installed packages changed" in n for n in run(tmp_path).notes)
    monkeypatch.setattr(harness_reuse, "_machine", lambda: "another computer")
    assert any("and is another computer" in n for n in run(tmp_path).notes)
    assert len(solves) == 4 and run(tmp_path).reused == [CASE]


def test_what_cannot_be_named_is_never_reused(tmp_path, solves, monkeypatch):
    def own(*args, **kwargs):
        return harness.DEFAULT_RUNNERS["inhouse"](*args, **kwargs)

    for _ in range(2):  # twice the same function: still not known to be the same
        assert run(tmp_path, runners={"inhouse": own}).reused == []
    assert any("supplied by the caller" in n for n in run(tmp_path).notes)  # nor does it stand for the real one
    monkeypatch.setattr(harness, "source_state", lambda: UNKNOWN + "a source file was edited after this process started")
    assert run(tmp_path).reused == [] and any("edited after this process" in n for n in run(tmp_path).notes)


def test_an_edit_while_the_case_runs_makes_it_unusable(tmp_path, solves, monkeypatch):
    states = iter([SOURCE, "fedcba9876543210"])
    monkeypatch.setattr(harness, "source_state", lambda: next(states))
    assert run(tmp_path).cases[0].made_with["source"] == UNKNOWN + "a source file was edited while the case ran"
    monkeypatch.setattr(harness, "source_state", lambda: SOURCE)
    assert run(tmp_path).reused == []


def test_old_damaged_and_failed_files_are_solved_again(tmp_path, solves):
    run(tmp_path)
    stored = tmp_path / "cases" / f"{CASE}.json"
    good = json.loads(stored.read_text(encoding="utf-8"))

    def after(data) -> list[str]:
        stored.write_text(data if isinstance(data, str) else json.dumps(data), encoding="utf-8")
        report = run(tmp_path)
        assert report.reused == []
        return report.notes

    assert any("does not say what it was made with" in n for n in after({**good, "made_with": {}}))
    assert any("cannot be read" in n for n in after(json.dumps(good)[:-50]))  # a process ended while it wrote
    failed = {**good, "runs": [{**good["runs"][0], "status": "failed", "code": "out_of_memory"}]}
    assert any("a solve or a mesh of the earlier run failed" in n for n in after(failed))
    # a solve that used up the same time limit is not worth another try
    slow = CaseReport.model_validate({**good, "runs": [{**good["runs"][0], "status": "failed", "code": "solve_timeout"}]})
    stored.write_text(slow.model_dump_json(), encoding="utf-8")
    assert read_stored(stored, slow.made_with) == (slow, None)


def test_a_case_whose_geometry_failed_once_is_solved_the_next_time(tmp_path, solves, monkeypatch):
    def crashed(*args, **kwargs):
        raise SolverError("the helper process went away", code="helper_crashed")

    with monkeypatch.context() as broken:
        broken.setattr(harness, "_geometry", crashed)
        first = run(tmp_path)
    assert first.cases[0].status == "not_run" and {r.code for r in first.cases[0].runs} == {"geometry_failed"} and not solves
    again = run(tmp_path)
    assert again.reused == [] and len(solves) == 1 and again.cases[0].status == "ran"
    assert any("could not start a solve (geometry_failed)" in note for note in again.notes)
    assert run(tmp_path).reused == [CASE] and len(solves) == 1


@pytest.mark.parametrize(("status", "code", "kept"), [
    *[("skipped", code, False) for code in BROKEN_CODES], ("refused", "not_supported", True), ("skipped", "mesh_over_budget", True)])
def test_what_is_broken_is_tried_again_and_a_refusal_is_kept(tmp_path, solves, status, code, kept):
    good = run(tmp_path).cases[0]
    stored = tmp_path / "cases" / f"{CASE}.json"
    stored.write_text(good.model_copy(update={"runs": [good.runs[0].model_copy(update={"status": status, "code": code})]}).model_dump_json(),
                      encoding="utf-8")
    assert (read_stored(stored, good.made_with)[0] is not None) is kept


def test_the_fingerprint_names_the_calculix_program(monkeypatch):
    case = get_case(CASE)
    settings = {"backends": ("inhouse", "ccx")}
    monkeypatch.setattr(harness_reuse, "calculix", lambda build: f"{build} one")
    one = fingerprint(case, case.targets, settings, source=SOURCE)
    monkeypatch.setattr(harness_reuse, "calculix", lambda build: f"{build} two")
    two = fingerprint(case, case.targets, settings, source=SOURCE)
    assert differences(one, one) == [] and differences(one, two) == ["calculix was multisolver one and is multisolver two"]
    assert "calculix" not in fingerprint(case, case.targets, {"backends": ("inhouse",)}, source=SOURCE)


def test_the_source_digest_follows_the_files_that_solve(tmp_path):
    for name in ("fem/a.py", "commands/b.py", "fem/__pycache__/a.pyc"):
        (tmp_path / name).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / name).write_text("x = 1", encoding="ascii")
    edited = source_state(tmp_path)
    assert edited.startswith(UNKNOWN)  # written after this process started: it may hold the older text

    def state() -> str:
        import os

        for p in tmp_path.rglob("*.*"):
            os.utime(p, (1e9, 1e9))
        return source_state(tmp_path)

    first = state()
    assert not first.startswith(UNKNOWN)
    (tmp_path / "commands/b.py").write_text("x = 2", encoding="ascii")
    (tmp_path / "fem/__pycache__/a.pyc").write_text("x = 2", encoding="ascii")
    assert state() == first
    (tmp_path / "fem/a.py").write_text("x = 2", encoding="ascii")
    assert state() != first


# ---------------------------------------------------------------------------------------- the time limit
def test_a_real_in_house_solve_ends_at_the_time_limit_and_the_run_goes_on(tmp_path):
    report = run(tmp_path, cases=(CASE, "patch_uniaxial"), timeout=1e-6, reuse=False)
    assert [c.id for c in report.cases] == [CASE, "patch_uniaxial"]
    for case in report.cases:
        (solve,) = case.runs
        assert (solve.status, solve.code) == ("failed", "solve_timeout") and "time limit of 1e-06 s" in solve.reason
        assert case.status == "not_run" and all(r.verdict == "not_run" and r.value is None for r in case.results)
    assert "time limit per solve: 1e-06 s" in (tmp_path / "report.md").read_text(encoding="utf-8")


def _slow(seconds, *, polls):
    def runner(mesh, study, materials, *, cancel, **kwargs):
        end = time.perf_counter() + seconds
        while time.perf_counter() < end:
            if polls and cancel():
                raise JobCancelled("stopped")
            time.sleep(0.01)
        return harness._inhouse_runner(mesh, study, materials, **{**kwargs, "cancel": None})

    return runner


def test_a_solve_that_polls_is_stopped_and_one_that_cannot_be_stopped_says_so(tmp_path):
    settings = {"backends": "inhouse", "levels": "coarse", "integration": "standard", "threads": THREADS, "timeout": 0.3}
    stopped = run_case(CASE, workdir=tmp_path, runners={"inhouse": _slow(30.0, polls=True)}, **settings)
    assert stopped.runs[0].code == "solve_timeout" and 0.3 <= stopped.runs[0].wall_time < 10.0
    late = run_case(CASE, workdir=tmp_path, runners={"inhouse": _slow(0.4, polls=False)}, **settings)
    assert late.runs[0].status == "ran" and any("ended after the time limit" in n for n in late.runs[0].notes)
    assert late.headline["inhouse:standard"].passed == 4  # its numbers are whole


def test_a_cancel_by_the_caller_is_no_timeout(tmp_path):
    asked = threading.Event()

    def runner(mesh, study, materials, *, cancel, **kwargs):
        asked.set()
        cancel()
        raise AssertionError("the cancel of the caller must come through")

    with pytest.raises(JobCancelled):
        run_case(CASE, workdir=tmp_path, backends="inhouse", levels="coarse", integration="standard",
                 runners={"inhouse": runner}, cancel=asked)


def test_calculix_keeps_its_own_limit(tmp_path):
    given = {}

    def ccx(mesh, study, materials, *, timeout, cancel, **kwargs):
        given.update(timeout=timeout, cancel=cancel)
        raise SolverError("CalculiX did not finish within the time limit (7.0 s)", code="ccx_timeout")

    report = run_case(CASE, workdir=tmp_path, backends="ccx", levels="coarse", timeout=7.0, runners={"ccx": ccx})
    assert given == {"timeout": 7.0, "cancel": None} and report.runs[0].code == "ccx_timeout"


# ------------------------------------------------------------------------------------- what the report states
def test_a_forced_device_is_in_the_report(tmp_path, solves):
    forced = run(tmp_path / "cpu", device="cpu")
    page = (tmp_path / "cpu" / "report.md").read_text(encoding="utf-8")
    assert forced.device == "cpu" and solves[0].solver.device == "cpu" and "device: cpu, forced on every study" in page
    assert "the thread count and the device ('cpu') on each study" in page
    free = run(tmp_path / "free")
    page = (tmp_path / "free" / "report.md").read_text(encoding="utf-8")
    assert free.device is None and "device: as each study asks" in page and "the thread count on each study and nothing else" in page


def test_a_run_that_is_ended_leaves_the_cases_it_had(tmp_path, solves, monkeypatch):
    """The report is written after every case: what a process ended during the second case leaves is the first one."""
    real = harness._run_case
    left = {}

    def look(case, opts):
        if case.id == "patch_uniaxial":
            left["report"] = harness.load_report(tmp_path / "report.json")
            left["page"] = (tmp_path / "report.md").read_text(encoding="utf-8")
        return real(case, opts)

    monkeypatch.setattr(harness, "_run_case", look)
    whole = run(tmp_path, cases=(CASE, "patch_uniaxial"))
    assert not left["report"].complete and [c.id for c in left["report"].cases] == [CASE]
    assert "**This run did not finish.**" in left["page"] and "1 of 2 case(s) were done" in left["page"]
    assert whole.complete and harness.load_report(tmp_path / "report.json").complete


# ------------------------------------------------------------------------------------------- the command
def test_the_command_continues_a_run_by_name(tmp_path, solves):
    from fea.core.workspace import Workspace
    from fea.engine.registry import LocalContext, call, load_commands

    load_commands()
    ctx = LocalContext(Workspace(tmp_path / "ws").ensure())
    args = {"cases": [CASE], "backends": ["inhouse"], "levels": ["coarse"], "integration": ["standard"], "threads": 2,
            "device": "cpu"}
    with pytest.raises(InputError) as refused:
        call("verify.run", {**args, "reuse": True}, ctx)
    assert refused.value.code == "reuse_needs_a_name" and not solves
    first = call("verify.run", {**args, "name": "a"}, ctx)
    again = call("verify.run", {**args, "name": "a", "reuse": True}, ctx)
    assert len(solves) == 1 and first.reused == [] and again.reused == [CASE] and again.complete
    assert first.json_path == str(tmp_path / "ws" / "verify" / "a" / "report.json")
    assert call("verify.report", {"run": "a"}, ctx).reused == [CASE]


def test_a_run_forced_onto_the_cpu_takes_no_gpu_lane(monkeypatch):
    import fea.solvers.api as api
    from fea.engine.registry import load_commands

    monkeypatch.setattr(api, "gpu_present", lambda: True)
    spec = load_commands()["verify.run"]
    assert spec.needs_gpu(spec.input_model(device="gpu")) and not spec.needs_gpu(spec.input_model(device="cpu"))
