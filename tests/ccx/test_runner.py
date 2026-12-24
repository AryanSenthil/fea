"""The CalculiX runner: environment and threads, errors, progress, cancel and timeout, outputs, version."""

from __future__ import annotations

import dataclasses
import threading
import time
from pathlib import Path

import psutil
import pytest
from test_model_helpers import need_build, run_dir

from fea.ccx import runner as runner_mod
from fea.ccx.model import write_deck
from fea.ccx.runner import CcxRun, ccx_version, parse_log, run_ccx, run_succeeded
from fea.core.config import settings
from fea.core.errors import InputError, JobCancelled, SolverError, ToolMissingError
from fea.core.materials import Material
from fea.core.study import MaterialAssignment, StudySpec
from fea.core.testing import box_mesh

#: A cancel or timeout must stop the solver within this many seconds (the owner's requirement: one second).
KILL_SECONDS = 1.0

MAT = Material(name="plastic_steel", youngs_modulus=200e9, poisson_ratio=0.3, density=7850.0, yield_strength=250e6,
               plastic_curve=[(250e6, 0.0), (400e6, 0.1)])
ROLLERS = "*BOUNDARY\nNF1,1,1\nNF3,2,2\nNF5,3,3\n"


def _nonlinear_deck(folder: Path, name: str, *, divisions=(4, 2, 2), increment=0.1, extra_step="") -> Path:
    """A plastic bar pulled past yield in fixed increments: several increments with iterations each."""
    mesh = box_mesh((1.0, 0.1, 0.2), divisions)
    study = StudySpec(name=name, type="nonlinear_static", materials=[MaterialAssignment(material=MAT)])
    step = (ROLLERS + "*STEP, NLGEOM, INC=100000\n*STATIC, DIRECT\n"
            f"{increment!r}, 1.0\n*DSLOAD\nSF2,P,-3.0e8\n{extra_step}*NODE PRINT, NSET=NF2\nU\n*END STEP\n")
    path = folder / f"{name}.inp"
    write_deck(path, mesh, study, {1: MAT}, step)
    return path


def _ccx_processes_in(folder: Path) -> list[psutil.Process]:
    found = []
    for p in psutil.process_iter(["name"]):
        try:
            if (p.info["name"] or "").lower() == "ccx.exe" and Path(p.cwd()).resolve() == folder.resolve():
                found.append(p)
        except psutil.Error:
            continue
    return found


# ------------------------------------------------------------------------------------- no CalculiX
def test_parse_log_errors_warnings_solver_threads():
    text = (" Using up to 3 cpu(s) for the stress calculation.\n\n"
            " Factoring the system of equations using the symmetric MUMPS solver\n"
            " *WARNING in e_c3d: nonpositive jacobian\n        determinant in element 5\n\n"
            " *ERROR reading *BOUNDARY: node set NOPE                       \n        has not yet been defined. \n"
            " *ERROR reading *BOUNDARY. Card image:\n        NOPE,3,3\n\n Job finished\n"
            "Total CalculiX Time: 0.25\n")
    got = parse_log(text)
    assert got["errors"] == ["*ERROR reading *BOUNDARY: node set NOPE has not yet been defined.",
                             "*ERROR reading *BOUNDARY. Card image: NOPE,3,3"]
    assert got["warnings"] == ["*WARNING in e_c3d: nonpositive jacobian determinant in element 5"]
    assert got["solver"] == "MUMPS" and got["cpus"] == {"stress calculation": 3}
    assert got["finished"] and got["ccx_time"] == 0.25


def test_error_with_return_code_zero_is_a_failure():
    run = CcxRun(jobname="j", job_dir=".", build="multisolver", executable="ccx", command=[], threads=1,
                 returncode=0, finished=True, errors=["*ERROR in something"])
    assert not run_succeeded(run)
    assert run_succeeded(dataclasses.replace(run, errors=[]))
    assert not run_succeeded(dataclasses.replace(run, errors=[], finished=False))
    assert not run_succeeded(dataclasses.replace(run, errors=[], returncode=201))


def test_bad_job_names_and_missing_deck():
    folder = run_dir("missing_deck")
    with pytest.raises(InputError) as err:
        run_ccx(folder, "nothing_here")
    assert err.value.code == "deck_missing"
    for bad in ("two words", "sub/dir", ""):
        with pytest.raises(InputError):
            run_ccx(folder, bad)
    with pytest.raises(InputError):
        run_ccx(folder, "x", build="abaqus")


def test_missing_executable_is_tool_missing(monkeypatch):
    folder = run_dir("missing_exe")
    (folder / "job.inp").write_text("*NODE\n1,0,0,0\n")
    fake = dataclasses.replace(settings(), ccx_multisolver=folder / "no_such" / "ccx.exe")
    monkeypatch.setattr(runner_mod, "settings", lambda: fake)
    with pytest.raises(ToolMissingError):
        run_ccx(folder, "job")


# ----------------------------------------------------------------------------------------- CalculiX
@pytest.mark.ccx
@pytest.mark.parametrize("build", ["multisolver", "conda"])
def test_threads_reach_the_program(build):
    need_build(build)
    folder = run_dir(f"threads_{build}")
    _nonlinear_deck(folder, "thr", increment=0.5)
    run = run_ccx(folder, "thr", build=build, threads=3)
    assert run.ok and run.threads == 3
    assert run.cpus["stress calculation"] == 3
    assert run.cpus["setting up the structure of the matrix"] == 3
    if build == "conda":
        assert run.solver == "spooles" and run.cpus["spooles"] == 3
    else:
        import json

        assert run.solver == "MUMPS"
        assert json.loads(Path(run.outputs["json"]).read_text())["meta"]["num_threads"] == 3


@pytest.mark.ccx
@pytest.mark.parametrize("build", ["multisolver", "conda"])
def test_deck_error_fails_cleanly(build):
    need_build(build)
    folder = run_dir(f"error_{build}")
    path = _nonlinear_deck(folder, "bad")
    path.write_text(path.read_text().replace("NF5,3,3", "NOSUCHSET,3,3"))
    with pytest.raises(SolverError) as err:
        run_ccx(folder, "bad", build=build, threads=2)
    assert err.value.code == "ccx_failed"
    assert "NOSUCHSET" in err.value.message
    assert "*ERROR" in err.value.details["log_tail"]
    run = run_ccx(folder, "bad", build=build, threads=2, check=False)
    assert not run.ok and not run.finished and run.returncode != 0
    assert any("NOSUCHSET" in e for e in run.errors)
    assert "frd" not in run.outputs or Path(run.outputs["frd"]).stat().st_size >= 0


@pytest.mark.ccx
def test_progress_reports_increments_and_outputs():
    folder = run_dir("progress")
    _nonlinear_deck(folder, "prog", increment=0.1)
    seen: list[tuple[float | None, str]] = []
    run = run_ccx(folder, "prog", threads=4, total_time=1.0, progress=lambda f, m: seen.append((f, m)))
    assert run.ok and run.increments == 10 and run.iterations >= 10
    fractions = [f for f, _ in seen if f is not None]
    assert fractions == sorted(fractions) and fractions[-1] == pytest.approx(1.0)
    assert any("increment" in m for _, m in seen)
    assert {"frd", "dat", "sta", "cvg", "json"} <= set(run.outputs)
    assert run.peak_memory_bytes is not None and run.peak_memory_bytes > 1_000_000
    assert run.wall_time > 0 and Path(run.log_path).read_text().count("Job finished") == 1


@pytest.mark.ccx
def test_stale_outputs_are_not_reported():
    need_build("conda")
    folder = run_dir("stale")
    _nonlinear_deck(folder, "old", increment=0.5)
    stale = folder / "old.json"
    stale.write_text("{}")
    old = time.time() - 3600
    import os

    os.utime(stale, (old, old))
    run = run_ccx(folder, "old", build="conda", threads=2)
    assert run.ok and "json" not in run.outputs and "frd" in run.outputs


def _long_run(folder: Path, name: str) -> None:
    _nonlinear_deck(folder, name, divisions=(8, 3, 3), increment=0.002)  # 500 increments: minutes if not stopped


@pytest.mark.ccx
@pytest.mark.parametrize("build", ["multisolver", "conda"])
def test_cancel_kills_the_tree_within_a_second(build):
    need_build(build)
    folder = run_dir(f"cancel_{build}")
    _long_run(folder, "long")
    stop = threading.Event()
    started = threading.Event()
    result: dict = {}

    def target():
        try:
            run_ccx(folder, "long", build=build, threads=2, cancel=stop,
                    progress=lambda f, m: started.set() if "increment" in m else None)
        except BaseException as exc:  # noqa: BLE001 - the test inspects it
            result["error"] = exc
        result["returned"] = time.perf_counter()

    worker = threading.Thread(target=target)
    worker.start()
    assert started.wait(60), "the run never reached its first increment"
    assert _ccx_processes_in(folder), "no CalculiX process found while running"
    t_cancel = time.perf_counter()
    stop.set()
    worker.join(30)
    assert not worker.is_alive()
    assert result["returned"] - t_cancel <= KILL_SECONDS
    err = result["error"]
    assert isinstance(err, JobCancelled)
    pid = err.details["run"]["pid"]
    assert not psutil.pid_exists(pid) or psutil.Process(pid).name().lower() != "ccx.exe"
    assert not _ccx_processes_in(folder)
    assert err.details["run"]["cancelled"] and not err.details["run"]["ok"]


@pytest.mark.ccx
def test_cancel_through_a_check_cancelled_callable():
    folder = run_dir("cancel_callable")
    _long_run(folder, "long")
    t0 = time.perf_counter()

    def check_cancelled():
        if time.perf_counter() - t0 > 1.5:
            raise JobCancelled("the job was cancelled")

    with pytest.raises(JobCancelled):
        run_ccx(folder, "long", threads=2, cancel=check_cancelled)
    assert time.perf_counter() - t0 <= 1.5 + KILL_SECONDS
    assert not _ccx_processes_in(folder)


@pytest.mark.ccx
@pytest.mark.parametrize("build", ["multisolver", "conda"])
def test_timeout_kills_the_tree(build):
    need_build(build)
    folder = run_dir(f"timeout_{build}")
    _long_run(folder, "long")
    limit = 2.0
    t0 = time.perf_counter()
    with pytest.raises(SolverError) as err:
        run_ccx(folder, "long", build=build, threads=2, timeout=limit)
    assert err.value.code == "ccx_timeout"
    assert time.perf_counter() - t0 <= limit + KILL_SECONDS
    assert not _ccx_processes_in(folder)
    assert err.value.details["run"]["timed_out"]


@pytest.mark.ccx
def test_version_of_both_builds():
    need_build("conda")
    assert ccx_version("multisolver").startswith("2.24 (MultiSolver edition v2.24-multisolver")
    assert ccx_version("conda") == "2.24"
