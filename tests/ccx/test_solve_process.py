"""``run_ccx_study`` as a process owner: cancel, time limit, failed runs, damaged files, the conda build.

Helpers come from ``test_solve_linear``. Every CalculiX run uses 4 threads.
"""

from __future__ import annotations

import threading
import time
from pathlib import Path

import numpy as np
import psutil
import pytest
from test_solve_linear import THREADS, assert_close, check, faces, run_dir, study

import fea.ccx.solve as solve_module
from fea.ccx import run_ccx_study
from fea.core.config import settings
from fea.core.errors import JobCancelled, SolverError
from fea.core.materials import Material
from fea.core.study import Fixed, Frictionless, Gravity, PressureLoad
from fea.core.testing import box_mesh

pytestmark = pytest.mark.ccx

#: A cancelled or timed-out study must be back within this many seconds (the owner's requirement: one second).
KILL_SECONDS = 1.0
HARDENING = Material(name="plastic_steel", youngs_modulus=200e9, poisson_ratio=0.3, density=7850.0,
                     yield_strength=250e6, plastic_curve=[(250e6, 0.0), (400e6, 0.1)])


def long_study():
    """A plastic bar pulled past yield in 500 small increments: minutes if nobody stops it."""
    mesh = box_mesh((1.0, 0.1, 0.2), (8, 3, 3))
    slide = [Frictionless(faces=faces("x0")), Frictionless(faces=faces("y0")), Frictionless(faces=faces("z0"))]
    spec = study("nonlinear_static", supports=slide, material=HARDENING,
                 nonlinear={"initial_increment": 0.002, "max_increment": 0.002, "max_increments": 100000},
                 loads=[PressureLoad(faces=faces("x1"), magnitude=-3.0e8)])
    return mesh, spec


def ccx_processes_in(folder: Path) -> list[psutil.Process]:
    found = []
    for p in psutil.process_iter(["name"]):
        try:
            if (p.info["name"] or "").lower() == "ccx.exe" and Path(p.cwd()).resolve() == folder.resolve():
                found.append(p)
        except psutil.Error:
            continue
    return found


def need_conda() -> None:
    if not settings().ccx_conda.is_file():
        pytest.skip("CalculiX (conda) not installed")


# =================================================================================== cancel
def test_cancel_mid_run_returns_promptly_and_leaves_no_process():
    mesh, spec = long_study()
    folder = run_dir("cancel_event")
    stop, started = threading.Event(), threading.Event()
    outcome: dict = {}

    def target():
        try:
            run_ccx_study(mesh, spec, None, workdir=folder, threads=THREADS, cancel=stop,
                          progress=lambda fraction, message: started.set() if "increment" in message else None)
        except BaseException as exc:  # noqa: BLE001 - the test inspects it
            outcome["error"] = exc
        outcome["returned"] = time.perf_counter()

    worker = threading.Thread(target=target)
    worker.start()
    try:
        assert started.wait(120), "the run never reached its first increment"
        assert ccx_processes_in(folder), "no CalculiX process found while the study runs"
        t_cancel = time.perf_counter()
        stop.set()
        worker.join(30)
    finally:
        stop.set()
        worker.join(60)
    assert not worker.is_alive()
    took = outcome["returned"] - t_cancel
    print(f"[measured] back {took:.3f} s after the cancel")
    assert took <= KILL_SECONDS
    assert isinstance(outcome["error"], JobCancelled)
    assert not ccx_processes_in(folder), "a CalculiX process outlived the cancelled study"
    assert (folder / "job.inp").is_file()  # the work folder stays for inspection


@pytest.mark.parametrize("style", ["raises", "returns_true"])
def test_cancel_through_a_callable(style):
    mesh, spec = long_study()
    folder = run_dir(f"cancel_callable_{style}")
    t0 = time.perf_counter()

    def check_cancelled():
        if time.perf_counter() - t0 > 2.0:
            if style == "raises":
                raise JobCancelled("the job was cancelled")
            return True
        return False

    with pytest.raises(JobCancelled):
        run_ccx_study(mesh, spec, None, workdir=folder, threads=THREADS, cancel=check_cancelled)
    assert time.perf_counter() - t0 <= 2.0 + KILL_SECONDS + 1.0  # the checks and the deck come before the solve
    assert not ccx_processes_in(folder)


def test_cancel_before_the_start_writes_nothing():
    mesh, spec = long_study()
    folder = run_dir("cancel_early")
    stop = threading.Event()
    stop.set()
    with pytest.raises(JobCancelled):
        run_ccx_study(mesh, spec, None, workdir=folder, threads=THREADS, cancel=stop)
    assert not folder.exists()


# ================================================================================= failures
def assert_clean_failure(err: SolverError, folder: Path, code: str) -> None:
    """A stable code, the kept work folder and the end of the CalculiX log in the hint, the run in the details."""
    assert isinstance(err, SolverError) and err.code == code
    assert str(folder) in err.hint and "Last lines of the CalculiX log" in err.hint
    assert err.details["workdir"] == str(folder)
    assert (folder / "job.inp").is_file() and (folder / "job.log").is_file()
    assert not ccx_processes_in(folder)


def test_a_study_calculix_objects_to_gives_a_clean_solver_error():
    """More buckling factors than the model can have: CalculiX prints *ERROR, so the run does not count.

    The same request in a modal study is the one named exception (``test_more_modes_than_the_model_has``);
    the buckling solver's message is a different one and stays a failure.
    """
    mesh = box_mesh((0.1, 0.1, 0.1), (1, 1, 1))
    spec = study("buckling", supports=[Fixed(faces=faces("z0"))], buckling={"n_modes": 500},
                 loads=[PressureLoad(faces=faces("z1"), magnitude=1.0e6)])
    folder = run_dir("broken_buckling")
    with pytest.raises(SolverError) as err:
        run_ccx_study(mesh, spec, None, workdir=folder, threads=THREADS)
    assert_clean_failure(err.value, folder, "ccx_failed")
    assert "arpackbu" in err.value.message
    assert "Buckling analysis" in err.value.hint  # lines of the log itself
    run = err.value.details["run"]
    assert run["errors"] and not run["ok"] and run["jobname"] == "job"


def test_more_modes_than_the_model_has():
    """"too many eigenvalues requested, number is reduced" is not a failed run: the modes found, and a warning."""
    mesh = box_mesh((0.1, 0.1, 0.1), (1, 1, 1))  # 27 nodes, 9 of them fixed: 54 free degrees of freedom
    spec = study("modal", supports=[Fixed(faces=faces("z0"))], modal={"n_modes": 500})
    result = run_ccx_study(mesh, spec, None, workdir=run_dir("reduced_modal"), threads=THREADS)
    modes = [s for s in result.steps if s.kind == "mode"]
    warning = check(result, "modes_reduced")
    found = len(modes)
    print(f"[measured] 500 modes asked for, CalculiX reduced the request to {warning.details['reduced_to']} "
          f"and returned {found}")
    assert len(result.steps) == found == warning.details["reduced_to"] == 53
    assert warning.status == "warn" and warning.kind == "gate"
    assert warning.details == {"requested": 500, "reduced_to": 53, "found": 53}
    assert (warning.value, warning.limit) == (53.0, 500.0) and "500" in warning.message and "53" in warning.message
    run = check(result, "ccx_run")
    assert run.status == "pass" and len(run.details["errors_accepted"]) == 1
    assert solve_module.REDUCED_MODES_MESSAGE.fullmatch(run.details["errors_accepted"][0])
    assert (result.summary["modes_requested"], result.summary["modes_found"]) == (500, 53)
    frequencies = [s.value for s in modes]
    assert frequencies == sorted(frequencies) and frequencies[0] > 0.0
    assert all(s.meta["frequency_source"] == "json" for s in modes[-1:])  # the JSON holds the last mode only


@pytest.mark.parametrize("log_errors", [
    ["*ERROR in arpack: too many eigenvalues requested number is reduced to: 53", "*ERROR in e_c3d: nonpositive jacobian"],
    ["*ERROR in arpack: too many eigenvalues requested"],
    ["*ERROR in arpackbu: too many eigenvalues requested number is reduced to: 53"],
    ["*ERROR in arpack: too many eigenvalues requested number is reduced to: 53 and something else"],
], ids=["second_error", "no_count", "other_routine", "more_text"])
def test_only_the_exact_reduced_modes_message_is_accepted(monkeypatch, log_errors):
    """The exception is one message in full; a run with anything else in its *ERROR lines stays failed."""
    real_run = solve_module.run_ccx

    def run_with_errors(job_dir, jobname, **kw):
        run = real_run(job_dir, jobname, **kw)
        run.errors, run.ok = list(log_errors), False
        raise SolverError("CalculiX reported an error", code="ccx_failed", details={"run": run.to_dict()})

    monkeypatch.setattr(solve_module, "run_ccx", run_with_errors)
    mesh = box_mesh((0.1, 0.1, 0.1), (1, 1, 1))
    spec = study("modal", supports=[Fixed(faces=faces("z0"))], modal={"n_modes": 3})
    with pytest.raises(SolverError) as err:
        run_ccx_study(mesh, spec, None, workdir=run_dir("reduced_not_exact"), threads=THREADS)
    assert err.value.code == "ccx_failed"


def test_the_reduced_modes_message_is_no_excuse_in_another_study_type(monkeypatch):
    real_run = solve_module.run_ccx

    def run_with_errors(job_dir, jobname, **kw):
        run = real_run(job_dir, jobname, **kw)
        run.errors, run.ok = ["*ERROR in arpack: too many eigenvalues requested number is reduced to: 53"], False
        raise SolverError("CalculiX reported an error", code="ccx_failed", details={"run": run.to_dict()})

    monkeypatch.setattr(solve_module, "run_ccx", run_with_errors)
    mesh = box_mesh((0.1, 0.1, 0.1), (1, 1, 1))
    spec = study("static", supports=[Fixed(faces=faces("z0"))], loads=[PressureLoad(faces=faces("z1"), magnitude=1.0e6)])
    with pytest.raises(SolverError) as err:
        run_ccx_study(mesh, spec, None, workdir=run_dir("reduced_not_modal"), threads=THREADS)
    assert err.value.code == "ccx_failed"


def test_time_limit_gives_a_clean_solver_error():
    mesh, spec = long_study()
    folder = run_dir("timeout")
    t0 = time.perf_counter()
    with pytest.raises(SolverError) as err:
        run_ccx_study(mesh, spec, None, workdir=folder, threads=THREADS, timeout=3.0)
    took = time.perf_counter() - t0
    print(f"[measured] a 3 s time limit came back after {took:.2f} s")
    assert took <= 3.0 + KILL_SECONDS + 2.0
    assert_clean_failure(err.value, folder, "ccx_timeout")
    assert err.value.details["run"]["timed_out"] is True


def test_the_time_limit_of_the_study_ends_a_run_started_through_run_study():
    """``solver.extra["ccx_time_limit"]``: before it, only ``run_ccx_study(timeout=...)`` could end a run that does not finish."""
    from fea.core.geometry import BodiesById
    from fea.core.study import MaterialAssignment
    from fea.studies.run import run_study

    mesh, spec = long_study()
    spec = spec.model_copy(update={"materials": [MaterialAssignment(bodies=BodiesById(ids=[1]), material=HARDENING)]})  # resolved
    spec.solver.extra["ccx_time_limit"] = 3.0
    folder = run_dir("timeout_by_option")
    t0 = time.perf_counter()
    with pytest.raises(SolverError) as err:
        run_study(mesh, spec, {1: HARDENING}, backend="ccx", confidence=False, workdir=folder)
    took = time.perf_counter() - t0
    print(f"[measured] a 3 s ccx_time_limit through run_study came back after {took:.2f} s")
    assert took <= 3.0 + KILL_SECONDS + 2.0  # measured 3.25 s; the checks of run_study before the run are in it
    assert_clean_failure(err.value, folder, "ccx_timeout")
    assert err.value.details["run"]["timed_out"] is True
    assert "the time limit of 3 s (solver.extra['ccx_time_limit'])" in err.value.message and "it was stopped after 3." in err.value.message
    assert err.value.hint.startswith("Raise solver.extra['ccx_time_limit']")


@pytest.mark.parametrize("damage", ["truncated", "missing"])
def test_damaged_result_files_give_a_clean_solver_error(monkeypatch, damage):
    """The run itself succeeds; the .frd file is then cut in half, or gone."""
    real_run = solve_module.run_ccx

    def run_then_damage(job_dir, jobname, **kw):
        run = real_run(job_dir, jobname, **kw)
        frd = Path(run.outputs["frd"])
        if damage == "truncated":
            data = frd.read_bytes()
            frd.write_bytes(data[: len(data) // 2])
        else:
            frd.unlink()
            del run.outputs["frd"]
        return run

    monkeypatch.setattr(solve_module, "run_ccx", run_then_damage)
    mesh = box_mesh((1.0, 0.1, 0.2), (4, 1, 1))
    spec = study("static", supports=[Fixed(faces=faces("x0"))], loads=[Gravity()])
    folder = run_dir(f"damaged_{damage}")
    with pytest.raises(SolverError) as err:
        run_ccx_study(mesh, spec, None, workdir=folder, threads=THREADS)
    assert_clean_failure(err.value, folder, f"ccx_output_{damage}")
    assert err.value.details["cause"]["code"].startswith("frd_")
    assert err.value.details["run"]["ok"] is True  # CalculiX itself had finished


# ================================================================================ the conda build
#: The two builds differ in equation solver (MUMPS, SPOOLES) and in where the numbers are read from (the
#: conda build writes no JSON, so displacements and reactions come from the .dat file, 7 digits).
BUILD_TOL = 1e-5


def test_conda_build_agrees_with_the_multisolver_build():
    need_conda()
    mesh = box_mesh((1.0, 0.1, 0.2), (6, 1, 2))
    spec = study("static", supports=[Fixed(faces=faces("x0"))],
                 loads=[PressureLoad(faces=faces("z1"), magnitude=2.0e4), Gravity()])
    main = run_ccx_study(mesh, spec, None, workdir=run_dir("build_multisolver"), threads=THREADS)
    conda = run_ccx_study(mesh, spec, None, workdir=run_dir("build_conda"), threads=THREADS, build="conda")
    assert main.provenance.backend == "ccx-multisolver" and conda.provenance.backend == "ccx-conda"
    assert conda.provenance.model_extra["build"] == "conda" and conda.provenance.versions["calculix"].startswith("2.")
    print(f"[measured] solvers: {main.provenance.linear_solver} and {conda.provenance.linear_solver}; "
          f"conda sources {conda.steps[0].meta['sources']}")
    assert conda.steps[0].meta["sources"]["displacement"] == "dat"  # no JSON from this build
    assert [s.kind for s in conda.steps] == [s.kind for s in main.steps] == ["static"]
    a, b = main.steps[0], conda.steps[0]
    assert set(a.node_fields) == set(b.node_fields) and set(a.elem_fields) == set(b.elem_fields) == {"stress_ip"}
    for name in ("displacement", "stress", "strain", "reaction_force"):
        assert_close(b.node_fields[name], a.node_fields[name], BUILD_TOL, what=f"{name}: conda against MultiSolver")
    assert_close(b.elem_fields["stress_ip"], a.elem_fields["stress_ip"], BUILD_TOL, what="stress_ip: conda against MultiSolver")
    total = np.asarray(main.summary["reaction_total"])
    assert_close(conda.summary["reaction_total"], total, BUILD_TOL, scale=float(np.linalg.norm(total)),
                 what="reaction total: conda against MultiSolver")
    for result in (main, conda):
        assert check(result, "ccx_run").status == "pass" and check(result, "force_balance").status == "pass"
    assert check(conda, "force_balance").details["source"] == "dat"
