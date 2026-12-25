"""A graphics card that is lost under a job. Every loss here is a stand-in error: no test makes a card time out."""

from __future__ import annotations

import os
import subprocess
import sys

import pytest
from test_scheduler import Rig
from test_worker_commands import CUDARuntimeError, wait_for_progress, wait_until

from fea.core.errors import InputError, SolverError
from fea.engine.gpu_loss import LOST, lost_gpu_error, lost_number
from fea.engine.local import LocalEngine, lost_gpu_named
from fea.engine.scheduler import make_lanes


@pytest.fixture(scope="module")
def rig(tmp_path_factory):
    """One GPU lane, which is a slot only: the commands never touch a card."""
    from fea.core.workspace import Workspace

    r = Rig(Workspace(tmp_path_factory.mktemp("gpu_loss") / "ws").ensure(), make_lanes(1, 1, gpus=[1], pin=False))
    yield r
    r.close()


# ------------------------------------------------------------------------------------- recognising it
@pytest.mark.parametrize(("exc", "number"), [
    (RuntimeError("Failed to synchronize device cuda:0: Warp CUDA error 702: the launch timed out (in function wp_ctx_synchronize, warp.cu:1)"), 702),
    (RuntimeError("CUDA error 709 detected on device cuda:0: context is destroyed"), 709),
    (RuntimeError("CUDA_ERROR_LAUNCH_TIMEOUT: the launch timed out and was terminated"), 702),
    (CUDARuntimeError(46), 46),
    (CUDARuntimeError(999), 999),
    (CUDARuntimeError(719), None),  # a kernel that failed: running it again would fail again
    (CUDARuntimeError(700), None),
    (CUDARuntimeError(2), None),  # out of memory is no loss
    (RuntimeError("Warp CUDA error 2: out of memory (in function wp_alloc_device, warp.cu:1)"), None),
    (RuntimeError("step 702 did not converge"), None),
    (ValueError("Warp CUDA error 702: quoted in some other error"), None),
])
def test_the_errors_of_the_cuda_layers(exc, number):
    assert lost_number(exc) == number


def test_the_cause_inside_a_wrapped_error_is_found():
    try:
        try:
            raise CUDARuntimeError(702)
        except RuntimeError as exc:
            raise SolverError("cuDSS failed", code="cudss_error") from exc
    except SolverError as exc:
        assert lost_number(exc) == 702
        told = lost_gpu_error(exc)
    assert told.code == "gpu_lost" and "702" in told.message and "TdrDelay" in told.hint and told.details["cuda_error"] == 702
    loop = RuntimeError("a")
    loop.__cause__ = RuntimeError("b")
    loop.__cause__.__cause__ = loop
    assert lost_number(loop) is None  # and it ends


def test_wrong_input_is_never_a_lost_card():
    exc = InputError("the thickness must be positive")
    exc.__cause__ = CUDARuntimeError(702)
    assert lost_number(exc) is None and lost_gpu_error(exc) is None


def test_the_real_cupy_errors_have_the_expected_shape():
    """In a process that sees no card: only the names, the numbers and the texts of the two classes are read."""
    code = ("from fea.core.config import apply_runtime_env; apply_runtime_env()\n"
            "from cupy_backends.cuda.api.runtime import CUDARuntimeError\n"
            "from cupy_backends.cuda.api.driver import CUDADriverError\n"
            "from fea.engine.gpu_loss import LOST, lost_number\n"
            "for n in LOST:\n"
            "    for kind in (CUDARuntimeError, CUDADriverError):\n"
            "        assert lost_number(kind(n)) == n, (kind, n)\n"
            "        assert lost_number(RuntimeError(str(kind(n)))) == n, str(kind(n))\n"
            "assert lost_number(CUDARuntimeError(719)) is None\n")
    if subprocess.run([sys.executable, "-c", "import cupy_backends"], capture_output=True).returncode:
        pytest.skip("CuPy is not installed")
    done = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=120, env={**os.environ, "CUDA_VISIBLE_DEVICES": "-1"})
    assert done.returncode == 0, done.stderr
    assert set(LOST) == {46, 702, 709, 999}


# ------------------------------------------------------------------------------------- one more run, and no loop
def _runs(rig, job):
    return [int(x) for x in (rig.workspace.run_dir(job.id) / "runs.txt").read_text(encoding="ascii").split()]


def test_a_job_that_loses_the_card_once_is_run_again_in_a_new_process(rig):
    job = rig.wait(rig.submit("etest.lose_gpu", {"losses": 1}, kind="gpu"))
    assert job.state == "succeeded" and job.error is None
    first, second = _runs(rig, job)
    assert first != second and job.result["pids"] == [first, second]  # a new process, so a new CUDA state
    assert [e.message for e in job.events if e.kind == "state"].count("succeeded") == 1
    assert sum("run once more" in e.message and "CUDA error 702" in e.message for e in job.events) == 1
    assert job.lane == "gpu-1"


def test_a_second_loss_ends_the_job(rig):
    job = rig.wait(rig.submit("etest.lose_gpu", {"losses": 99}, kind="gpu"))
    assert job.state == "failed" and job.error["code"] == "gpu_lost" and len(_runs(rig, job)) == 2
    assert "second run" in job.error["message"] and job.error["details"]["runs"] == 2 and "TdrDelay" in job.error["hint"]
    after = rig.wait(rig.submit("etest.lose_gpu", {"losses": 0}, kind="gpu"))
    assert after.state == "succeeded"  # the lane is free


def test_an_error_about_the_input_is_not_run_again(rig):
    job = rig.wait(rig.submit("etest.lose_gpu", {"losses": 99, "layer": "wrong_input"}, kind="gpu"))
    assert job.state == "failed" and job.error["code"] != "gpu_lost" and len(_runs(rig, job)) == 1


def test_a_cancel_reaches_the_second_run(rig):
    job_id = rig.submit("etest.lose_gpu", {"losses": 1, "before": 2.0}, kind="gpu")
    wait_for_progress(rig.catalog, job_id)
    assert wait_until(lambda: any(e.message == "run 2" for e in rig.catalog.events(job_id)), 60)
    rig.cancel(job_id)
    assert rig.wait(job_id).state == "cancelled"


def test_the_time_limit_counts_both_runs(rig):
    job_id = rig.catalog.create_job("etest.lose_gpu", {"losses": 1, "before": 4.0}, lane_kind="gpu", time_limit_s=7.0)[0].id
    rig.scheduler.notify()
    job = rig.wait(job_id)
    assert job.error["code"] == "job_time_limit" and job.error["details"]["time_used_s"] < 12.0


# ------------------------------------------------------------------------------------- without the service
def test_in_one_process_the_loss_is_named_and_not_repeated(workspace):
    engine = LocalEngine(workspace)
    try:
        job = engine.wait(engine.submit("etest.lose_gpu", {"losses": 1}).id, 30)
    finally:
        engine.close()
    assert job.state == "failed" and job.error["code"] == "gpu_lost" and "start the engine again" in job.error["hint"]


def test_other_errors_pass_unchanged():
    with pytest.raises(ZeroDivisionError), lost_gpu_named():
        raise ZeroDivisionError
