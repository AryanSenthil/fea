"""Defects of the CalculiX runner found in review: how a run ends, what is counted, whose files they are.

Most tests run a small Python script in place of CalculiX: ``ccx -i job`` becomes ``python -i job``, which runs
the file ``job`` in the job folder and exits (standard input is empty).
"""

from __future__ import annotations

import dataclasses
import math
import re
import subprocess
import sys
import time
from pathlib import Path

import psutil
import pytest
from test_model_helpers import CCX_THREADS, need_build, run_dir

from fea.ccx import runner as runner_mod
from fea.ccx.model import write_deck
from fea.ccx.runner import parse_log, run_ccx
from fea.core.config import settings
from fea.core.errors import FeaError, InputError, JobCancelled, SolverError
from fea.core.study import MaterialAssignment, StudySpec
from fea.core.testing import box_mesh

windows = pytest.mark.skipif(sys.platform != "win32", reason="Windows job objects and handles")
STA = "SUMMARY OF JOB INFORMATION\n  STEP      INC     ATT  ITRS     TOT TIME     STEP TIME      INC TIME\n"


def _rows(n: int, total: int = 10) -> str:
    return STA + "".join(f"      1 {i:>10}      1     3  {i / total:.6E}  {i / total:.6E}  {1 / total:.6E}\n"
                         for i in range(1, n + 1))


@pytest.fixture
def fake(tmp_path, monkeypatch):
    """``fake(script)`` puts the script in place of CalculiX and returns the job folder."""
    python = getattr(sys, "_base_executable", sys.executable)
    monkeypatch.setattr(runner_mod, "settings",
                        lambda: dataclasses.replace(settings(), ccx_multisolver=Path(python)))

    def make(script: str) -> Path:
        head = "import os, subprocess, sys, time\nfrom pathlib import Path\n"
        (tmp_path / "job").write_text(head + script + "\nprint(' Job finished', flush=True)\n")
        (tmp_path / "job.inp").write_text("*NODE\n1,0.,0.,0.\n")
        return tmp_path

    return make


# ------------------------------------------------------------------------------------- the log
def test_a_cut_off_time_leaves_the_outcome_readable():
    assert parse_log("Total CalculiX Time: 1.23E+")["ccx_time"] is None
    assert parse_log(" Job finished\n\nTotal CalculiX Time: 1.25e+01\r\n")["ccx_time"] == 12.5


def test_only_the_banner_line_means_finished():
    assert not parse_log(" Previous Job finished early\n")["finished"]
    assert not parse_log(" *INFO: Job finished before the output was written\n")["finished"]
    assert parse_log("x\n Job finished\n\n")["finished"] and parse_log(" Job finished\r\n")["finished"]


def _watcher(folder: Path, log: str, sta: str = ""):
    seen: list[str] = []
    (folder / "j.log").write_text(log)
    (folder / "j.sta").write_text(sta)
    return runner_mod._Watcher(folder, "j", folder / "j.log", {}, lambda f, m: seen.append(m), None), seen


def test_progress_follows_the_order_of_the_log(tmp_path):
    watcher, seen = _watcher(tmp_path, " increment 1 attempt 1 \n iteration 4\n\n increment 2 attempt 1 \n")
    watcher.poll()
    assert seen == ["CalculiX started; working on increment 2 attempt 1"]


def test_progress_does_not_work_on_a_finished_increment(tmp_path):
    watcher, seen = _watcher(tmp_path, " increment 3 attempt 1 \n iteration 2\n", _rows(3))
    watcher.poll()
    assert seen == ["CalculiX step 1 increment 3 converged at step time 0.3"]
    with (tmp_path / "j.log").open("a") as fh:
        fh.write(" increment 1 attempt 1 \n iteration 1\n")  # the next step
    watcher.poll()
    assert seen[-1].endswith("working on increment 1 attempt 1, iteration 1")


# ------------------------------------------------------------------------------ how a run ends
def test_zero_threads_is_refused(fake):
    with pytest.raises(InputError, match="threads"):
        run_ccx(fake(""), "job", threads=0)


def test_a_run_past_its_limit_is_timed_out(fake, monkeypatch):
    monkeypatch.setattr(runner_mod, "POLL_SECONDS", 2.0)  # the solver ends between two looks at the clock
    folder = fake("time.sleep(0.5)")
    t0 = time.perf_counter()
    run = run_ccx(folder, "job", timeout=0.1, check=False)
    assert run.timed_out and not run.ok and time.perf_counter() - t0 < 1.5
    assert run_ccx(folder, "job", timeout=60.0).ok


def test_the_end_of_a_run_is_noticed_at_once(fake, monkeypatch):
    monkeypatch.setattr(runner_mod, "POLL_SECONDS", 5.0)
    assert run_ccx(fake(""), "job").wall_time < 4.0


def test_cancel_before_the_start_starts_nothing(fake):
    folder = fake("Path('started').touch()")
    (folder / "job.log").write_text("the log of the run before\n")
    with pytest.raises(JobCancelled):
        run_ccx(folder, "job", cancel=lambda: True)
    run = run_ccx(folder, "job", cancel=lambda: True, check=False)
    assert run.cancelled and not run.ok and run.pid is None and not run.outputs
    assert not (folder / "started").exists() and "before" in (folder / "job.log").read_text()


def test_cancel_from_the_last_progress_message_counts(fake, monkeypatch):
    monkeypatch.setattr(runner_mod, "POLL_SECONDS", 2.0)  # the increments are first seen after the end

    def progress(fraction, message):
        if fraction == 1.0:
            raise JobCancelled("stop")

    folder = fake(f"Path('job.sta').write_text({_rows(10)!r})")
    run = run_ccx(folder, "job", total_time=1.0, progress=progress, check=False)
    assert run.cancelled and not run.ok
    with pytest.raises(JobCancelled):
        run_ccx(folder, "job", total_time=1.0, progress=progress)


def test_a_cancelled_run_counts_the_last_increments(fake):
    folder = fake(f"Path('tmp').write_text({_rows(10)!r}); os.replace('tmp', 'job.sta'); time.sleep(60)")
    run = run_ccx(folder, "job", cancel=(folder / "job.sta").exists, check=False)
    assert run.cancelled and run.increments == 10


def test_an_unreadable_log_is_not_a_solver_failure(fake, monkeypatch):
    folder = fake("")
    real, left = runner_mod._open_shared, [10**9]

    def locked(path):
        if Path(path).suffix == ".log" and left[0] > 0:
            left[0] -= 1
            raise PermissionError(13, "the file is used by another process")
        return real(path)

    monkeypatch.setattr(runner_mod, "_open_shared", locked)
    monkeypatch.setattr(runner_mod, "LOG_READ_WAIT_SECONDS", 0.01, raising=False)
    with pytest.raises(SolverError, match="used by another process") as err:
        run_ccx(folder, "job")
    assert err.value.code == "ccx_log_unreadable" and err.value.details["run"]["returncode"] == 0
    monkeypatch.setattr(runner_mod, "POLL_SECONDS", 5.0)
    left[0] = 5  # held for a moment only: two looks while it runs, then the final read
    assert run_ccx(folder, "job").ok


def test_files_rewritten_within_one_clock_tick_belong_to_the_run(fake):
    script = f"""
for name, text in (("job.dat", "new and longer"), ("job.sta", {_rows(4)!r})):
    old = os.stat(name).st_mtime_ns
    Path(name).write_text(text)
    os.utime(name, ns=(old, old))
"""
    folder = fake(script)
    for name in ("job.dat", "job.sta", "job.frd"):
        (folder / name).write_text("old")
    run = run_ccx(folder, "job")
    assert run.increments == 4 and {"dat", "sta"} <= set(run.outputs) and "frd" not in run.outputs


# ------------------------------------------------------------------------------- the processes
CHILD = "subprocess.Popen([sys.executable, '-c', {code!r}])"


@windows
def test_cancel_takes_a_worker_started_at_once(fake):
    code = "import os, time; open('worker', 'w').write(str(os.getpid())); time.sleep(120)"
    folder = fake(CHILD.format(code=code) + "\ntime.sleep(120)")

    def worker_runs():
        return (folder / "worker").exists() and (folder / "worker").read_text() != ""

    run = run_ccx(folder, "job", cancel=worker_runs, timeout=60, check=False)
    assert run.cancelled and not psutil.pid_exists(int((folder / "worker").read_text()))


@windows
def test_the_solver_waits_until_it_is_in_the_job(fake, monkeypatch):
    """Nothing may run before the job object holds the solver: a child started earlier would escape a kill."""
    from fea.engine.winjob import JobObject

    folder = fake("Path('started').touch()")
    real, early = JobObject._assign_handle, []

    def slow(self, *args):
        time.sleep(0.5)
        early.append((folder / "started").exists())
        return real(self, *args)

    monkeypatch.setattr(JobObject, "_assign_handle", slow)
    assert run_ccx(folder, "job").ok
    assert early == [False] and (folder / "started").exists()


@windows
def test_peak_memory_is_that_of_the_whole_tree(fake):
    hold = "b = bytearray(200_000_000)"
    folder = fake(CHILD.format(code=f"{hold}; import time; time.sleep(1.0)") + f".poll()\n{hold}\ntime.sleep(1.2)")
    assert run_ccx(folder, "job").peak_memory_bytes > 400_000_000


def test_kill_leaves_a_process_that_got_an_old_id(monkeypatch):
    """An id seen earlier and since given to another program must not be killed."""
    args = [getattr(sys, "_base_executable", sys.executable), "-c", "import time; time.sleep(60)"]
    solver, bystander = subprocess.Popen(args), subprocess.Popen(args)
    try:
        seen = psutil.Process(bystander.pid)
        seen._ident = (bystander.pid, seen.create_time() - 100.0)  # the child that had this id before
        monkeypatch.setattr(runner_mod, "KILL_WAIT_SECONDS", 1.0)
        runner_mod._kill_tree(solver, None, {seen})
        assert solver.poll() is not None and bystander.poll() is None
    finally:
        for p in (solver, bystander):
            p.kill()
            p.wait()


@windows
def test_a_solver_that_cannot_be_killed_is_reported(fake, monkeypatch):
    from fea.engine.winjob import JobObject

    def refuse(*args, **kwargs):
        raise FeaError("access denied")

    def denied(self):
        raise psutil.AccessDenied(self.pid)

    def denied_popen(self):
        raise PermissionError(13, "access denied")

    monkeypatch.setattr(JobObject, "terminate", refuse)
    monkeypatch.setattr(psutil.Process, "kill", denied)
    monkeypatch.setattr(subprocess.Popen, "kill", denied_popen)
    monkeypatch.setattr(runner_mod, "KILL_WAIT_SECONDS", 0.3)
    folder = fake("Path('started').write_text(str(os.getpid())); time.sleep(120)")
    t0 = time.perf_counter()
    with pytest.raises(SolverError) as err:
        run_ccx(folder, "job", timeout=1.0)
    assert err.value.code == "ccx_kill_failed" and time.perf_counter() - t0 < 10.0
    pid = err.value.details["pid"]  # closing the job object ends it after all
    assert not psutil.pid_exists(pid) or psutil.wait_procs([psutil.Process(pid)], timeout=5)[1] == []


@windows
def test_a_failed_open_gives_the_handle_back(tmp_path, monkeypatch):
    import msvcrt

    path = tmp_path / "a.sta"
    path.write_text("x")

    def full(handle, flags):
        raise OSError(24, "too many open files")

    runner_mod._open_shared(path).close()
    monkeypatch.setattr(msvcrt, "open_osfhandle", full)
    before = psutil.Process().num_handles()
    for _ in range(200):
        with pytest.raises(OSError, match="too many"):
            runner_mod._open_shared(path)
    assert psutil.Process().num_handles() - before < 100


# ------------------------------------------------------------------------------------ CalculiX
@pytest.mark.ccx
@pytest.mark.parametrize("build", ["multisolver", "conda"])
def test_increments_of_explicit_steps(build):
    """The .sta file has no row for an explicit step; its increments are the step time over the chosen increment."""
    need_build(build)
    folder = run_dir(f"review_explicit_{build}")
    mesh = box_mesh((0.1, 0.02, 0.02), (6, 1, 1))
    study = StudySpec(name="e", type="static", materials=[MaterialAssignment(material="steel")])
    head = "*STEP, INC=100000\n"
    static = head + "*STATIC\n0.5,1.\n*BOUNDARY\nNF1,1,3\n*DSLOAD\nSF2,P,1.E5\n*NODE FILE\nU\n*END STEP\n"
    times = (2.5e-5, 1.1e-5)
    explicit = [head + f"*DYNAMIC, EXPLICIT\n1.e-7,{t!r}\n*NODE FILE, FREQUENCY={f}\nU\n*END STEP\n"
                for t, f in zip(times, (7, 100000), strict=True)]
    write_deck(folder / "job.inp", mesh, study, None, static + "".join(explicit))
    run = run_ccx(folder, "job", build=build, threads=CCX_THREADS)
    chosen = [float(x) for x in re.findall(r"SELECTED time increment.*?:\s*(\S+)", Path(run.log_path).read_text())]
    counts = [math.ceil(t / dt * (1 - 1e-6)) for t, dt in zip(times, chosen, strict=True)]
    assert min(counts) > 20
    assert run.increments == 1 + sum(counts) and "explicit" in run.increments_note
    # without a result file the number is not known, and is not given as zero
    deck = re.sub(r"\*NODE FILE.*\nU\n", "", (folder / "job.inp").read_text())
    (folder / "bare.inp").write_text(deck)
    bare = run_ccx(folder, "bare", build=build, threads=CCX_THREADS)
    assert bare.ok and (bare.increments is None or bare.increments == run.increments) and bare.increments_note
