"""What a nonlinear study's ``solver.precision`` does, what the result says ran, and why a run had no GPU.

``double`` was accepted and ignored: the GPU solver was always opened with the emulated float64 factor.
"""

import os
import subprocess
import sys
import types
from pathlib import Path

import numpy as np
import pytest
import scipy.sparse as sp
from nonlinear_helpers import assigned, faces

import fea.solvers.base
from fea.core.config import settings
from fea.core.errors import InputError
from fea.core.materials import Material
from fea.core.study import ForceLoad, Frictionless, NonlinearOptions, SolverOptions, StudySpec
from fea.core.testing import box_mesh
from fea.nonlinear import linsolve
from fea.nonlinear.linsolve import SessionSolve, SparseLU, gpu_usable
from fea.nonlinear.study import run_nonlinear_study

STEEL = Material(name="steel", youngs_modulus=200e9, poisson_ratio=0.3, density=7800.0, yield_strength=250e6)
#: What a factor of each precision says about its own arithmetic (``fea.solvers.gpu``).
ARITHMETIC = {"emulated": "fp64emu53", "double": "fp64"}


def _study(**solver) -> StudySpec:
    return StudySpec(
        name="bar", type="nonlinear_static", materials=[assigned(STEEL)],
        supports=[Frictionless(faces=faces(k)) for k in (1, 3, 5)], loads=[ForceLoad(faces=faces(2), vector=(1e8, 0.0, 0.0))],
        nonlinear=NonlinearOptions(large_deformation=False, initial_increment=0.5, max_increment=0.5), solver=SolverOptions(**solver))


class _FakeCard:
    """The GPU solver as the session sees it: it solves on the CPU and reports the arithmetic it was opened with."""

    def __init__(self, precision: str, opened: list[str]):
        self.precision = precision
        opened.append(precision)

    def factorize(self, a, *, symmetric=True, positive_definite=False):
        matrix, lu = sp.csc_matrix(a), SparseLU()
        return types.SimpleNamespace(n=a.shape[0], stats={"arithmetic": ARITHMETIC[self.precision], "negative_pivots": 0},
                                     solve=lambda b: lu(matrix, b), free=lambda: None)

    def close(self):
        pass


@pytest.fixture
def card(monkeypatch):
    """A usable GPU without the hardware; ``opened`` lists the precisions it was opened with, ``missing`` what it lacks."""
    state = types.SimpleNamespace(opened=[], missing=set())

    def get_solver(name, *, device, precision, threads=None):
        if precision in state.missing:
            raise InputError(f"unknown precision '{precision}'")
        return _FakeCard(precision, state.opened)

    monkeypatch.setattr(linsolve, "gpu_usable", lambda: (True, ""))
    monkeypatch.setattr(SessionSolve, "_gpu_index", lambda self: 0)
    monkeypatch.setattr(fea.solvers.base, "get_solver", get_solver)
    return state


def _about_precision(result) -> str:
    (text,) = [note for note in result.provenance.notes if note.startswith("the Newton tangent was factorised")]
    return text


@pytest.mark.parametrize("asked, opened, said", [
    ("double", "double", "on the GPU in native float64 (fp64); the study asked for precision 'double'"),
    ("emulated", "emulated", "on the GPU in cuDSS's emulated float64 (fp64emu53); the study asked for precision 'emulated'"),
    ("mixed", "emulated", "on the GPU in cuDSS's emulated float64 (fp64emu53); the study's precision 'mixed' applies to the linear engines "
                          "and was not used"),
])
def test_the_gpu_solver_is_opened_with_the_precision_of_the_study(card, asked, opened, said):
    result = run_nonlinear_study(box_mesh((2.0, 1.0, 1.0), (2, 1, 1)), _study(device="gpu", precision=asked), {1: STEEL})
    assert card.opened == [opened]
    assert result.summary["linear_solves"]["gpu_precision"] == opened
    assert result.provenance.precision == ARITHMETIC[opened]
    assert result.provenance.precision_requested == asked and result.provenance.factor_arithmetic == {"gpu": ARITHMETIC[opened]}
    assert said in _about_precision(result)


def test_a_precision_the_gpu_solver_lacks_is_reported_with_what_ran_instead(card):
    card.missing.add("double")
    result = run_nonlinear_study(box_mesh((2.0, 1.0, 1.0), (2, 1, 1)), _study(device="gpu", precision="double"), {1: STEEL})
    assert card.opened == ["emulated"] and result.provenance.factor_arithmetic == {"gpu": "fp64emu53"}
    assert "in cuDSS's emulated float64 (fp64emu53); the study's precision 'double' was not available there" in _about_precision(result)


@pytest.mark.parametrize("asked, said", [
    ("double", "the study asked for precision 'double'"),
    ("emulated", "the study's precision 'emulated' is an arithmetic of the GPU solver and was not used"),
    ("mixed", "the study's precision 'mixed' applies to the linear engines and was not used"),
])
def test_a_run_on_the_cpu_says_what_became_of_the_precision(asked, said):
    result = run_nonlinear_study(box_mesh((2.0, 1.0, 1.0), (2, 1, 1)), _study(device="cpu", precision=asked), {1: STEEL})
    assert result.provenance.factor_arithmetic == {"cpu": "fp64"}
    assert _about_precision(result) == f"the Newton tangent was factorised on the CPU in native float64; {said}"
    stated = " ".join(a.text for a in result.assumptions)
    assert "FP32" not in stated  # true of the linear engines only
    assert (f"'{asked}'" in stated and "was not used" in stated) is (asked != "double")


def test_a_solver_of_the_caller_is_not_credited_with_a_precision():
    lu = SparseLU()
    result = run_nonlinear_study(box_mesh((2.0, 1.0, 1.0), (2, 1, 1)), _study(precision="double"), {1: STEEL}, linear_solve=lu)
    assert result.provenance.factor_arithmetic is None
    assert any("precision 'double' was not passed on" in note for note in result.provenance.notes)


def test_options_of_other_engines_are_named_as_not_used():
    study = _study(device="cpu", extra={"explicit_dt_safety": 0.5, "nl_max_iterations": 12})
    result = run_nonlinear_study(box_mesh((2.0, 1.0, 1.0), (2, 1, 1)), study, {1: STEEL})
    assert result.summary["max_iterations"] == 12
    (note,) = [n for n in result.provenance.notes if n.startswith("solver.extra:")]
    assert "explicit_dt_safety was not used" in note and "nl_max_iterations" not in note


# --------------------------------------------------------------------------- why there was no GPU
@pytest.fixture
def machine(monkeypatch):
    """Settings read anew: call it with the value of FEA_GPU_DEVICE (None: not set) and the module this process runs."""

    def start(device: str | None, module: str | None = None):
        if device is None:
            monkeypatch.delenv("FEA_GPU_DEVICE", raising=False)
        else:
            monkeypatch.setenv("FEA_GPU_DEVICE", device)
        spec = None if module is None else types.SimpleNamespace(name=module)
        monkeypatch.setattr(sys.modules["__main__"], "__spec__", spec, raising=False)
        settings.cache_clear()

    yield start
    monkeypatch.undo()
    settings.cache_clear()


def test_a_job_on_a_cpu_lane_says_so_and_not_that_the_gpu_is_switched_off(machine):
    """The engine starts the worker of a CPU lane with FEA_GPU_DEVICE=none; the owner switched nothing off."""
    from fea.engine import worker

    assert worker.lane_environment("cpu", 4)[linsolve.GPU_DEVICE_ENV] == "none" and worker.__name__ == linsolve.WORKER_MODULE
    machine("none", linsolve.WORKER_MODULE)
    assert gpu_usable() == (False, "this job runs on a CPU lane, which is given no GPU")
    result = run_nonlinear_study(box_mesh((2.0, 1.0, 1.0), (2, 1, 1)), _study(), {1: STEEL})
    notes = " ".join(result.provenance.notes)
    assert "the GPU was not used (this job runs on a CPU lane, which is given no GPU)" in notes and "switched off" not in notes


PROBE = """
from pydantic import BaseModel
from fea.engine.registry import command
from fea.nonlinear.linsolve import gpu_usable

class Nothing(BaseModel):
    pass

class Answer(BaseModel):
    usable: bool
    why: str

@command("probe.gpu", summary="Whether this worker may use a GPU", input=Nothing, output=Answer, long_running=True)
def _probe(ctx, args):
    usable, why = gpu_usable()
    return Answer(usable=usable, why=why)
"""


def test_a_real_worker_of_a_cpu_lane_gives_the_same_reason(tmp_path):
    """The reason is found from the module the process was started with, so ask a worker started the way the engine starts it."""
    from fea.core.workspace import Workspace
    from fea.engine.store import Catalog

    (tmp_path / "gpu_probe_command.py").write_text(PROBE, encoding="utf-8")
    workspace = Workspace(tmp_path / "ws").ensure()
    catalog = Catalog(workspace)
    try:
        job = catalog.create_job("probe.gpu", {})[0]
        env = {k: v for k, v in os.environ.items() if k not in ("CUDA_VISIBLE_DEVICES", "FEA_GPU_DEVICE", "FEA_CPU_THREADS")}
        env["PYTHONPATH"] = os.pathsep.join([str(Path(linsolve.__file__).resolve().parents[2]), str(tmp_path)])
        subprocess.run([sys.executable, "-m", linsolve.WORKER_MODULE, "--workspace", str(workspace.root), "--job", job.id, "--import",
                        "gpu_probe_command", "--lane", "cpu-0", "--threads", "2"], env=env, check=True, capture_output=True, timeout=120)
        assert catalog.get_job(job.id).result == {"usable": False, "why": "this job runs on a CPU lane, which is given no GPU"}
    finally:
        catalog.close()


def test_a_process_started_without_a_gpu_names_the_variable(machine):
    machine("none")
    assert gpu_usable() == (False, "GPU use is switched off for this process (FEA_GPU_DEVICE is none)")


def test_a_machine_without_a_gpu_names_its_setting(machine, monkeypatch):
    machine(None)
    off = types.SimpleNamespace(gpu_device=None, gpu_lanes=None)
    monkeypatch.setattr("fea.core.config.settings", lambda: off)
    assert gpu_usable() == (False, "GPU use is switched off on this machine (gpu_device is none)")


# --------------------------------------------------------------------------- the real card
@pytest.mark.gpu
def test_both_double_precisions_of_the_card_run_and_agree():
    ok, why = gpu_usable()
    if not ok:
        pytest.skip(why)
    mesh = box_mesh((2.0, 1.0, 1.0), (4, 2, 2))
    runs = {asked: run_nonlinear_study(mesh, _study(device="gpu", precision=asked), {1: STEEL}) for asked in ("double", "emulated")}
    for asked, result in runs.items():
        assert result.provenance.linear_solver == "cudss" and result.provenance.factor_arithmetic == {"gpu": ARITHMETIC[asked]}
        assert result.summary["linear_solves"]["gpu_precision"] == asked
    a, b = (r.steps[-1].node_fields["displacement"] for r in runs.values())
    assert np.abs(a - b).max() < 1e-12 * np.abs(a).max()
