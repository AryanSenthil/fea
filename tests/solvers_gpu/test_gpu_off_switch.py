"""GPU use switched off for the process (``FEA_GPU_DEVICE=none``): the solver fails with the shared, clear error."""

import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import scipy.sparse as sp

from fea.core.config import settings
from fea.core.errors import InputError, ToolMissingError
from fea.core.gpu import resolve_device, warp
from fea.solvers.base import get_solver

cp = pytest.importorskip("cupy")

from fea.solvers.gpu import CudssSolver, GpuFactorization, gmres_gpu, pcg_gpu, solve_mixed, warm_up  # noqa: E402

pytestmark = pytest.mark.gpu

SRC = Path(__file__).resolve().parents[2] / "src"
#: What a fresh interpreter does with the switch off: import the package, ask the solver table, look at what got loaded.
FRESH_PROCESS = """
import sys
from fea.core.errors import ToolMissingError
from fea.solvers.base import get_solver
for attempt in ("import", "table"):
    try:
        if attempt == "import":
            import fea.solvers.gpu
        else:
            get_solver("cudss", precision="mixed")
        print(attempt, "no error")
    except ToolMissingError as exc:
        print(attempt, exc.code, "|", exc.message)
print("loaded", sorted(m for m in ("cupy", "nvmath", "warp") if m in sys.modules))
"""


@pytest.fixture
def gpu_off(monkeypatch):
    """Switch GPU use off for the rest of the test (the setting is read again afterwards)."""
    monkeypatch.setenv("FEA_GPU_DEVICE", "none")
    settings.cache_clear()
    yield
    monkeypatch.undo()
    settings.cache_clear()


def small_system() -> tuple[sp.csr_matrix, np.ndarray]:
    A = (sp.diags([4.0] * 200) + sp.diags([-1.0] * 199, 1) + sp.diags([-1.0] * 199, -1)).tocsr()
    return A, np.ones(200)


def test_a_fresh_process_with_the_switch_off_gets_the_clear_error_and_loads_nothing():
    env = {**os.environ, "FEA_GPU_DEVICE": "none", "PYTHONPATH": str(SRC)}
    run = subprocess.run([sys.executable, "-c", FRESH_PROCESS], env=env, capture_output=True, text=True, timeout=120, check=False)
    assert run.returncode == 0, run.stderr
    lines = run.stdout.strip().splitlines()
    assert lines[0] == "import tool_missing | GPU use is switched off for this process"
    assert lines[1] == "table tool_missing | GPU use is switched off for this process"
    assert lines[2] == "loaded []"  # neither CuPy nor nvmath nor Warp was imported on the way to the error


def test_every_entry_point_raises_the_shared_error_once_the_switch_is_off(gpu_off):
    A, b = small_system()
    calls = {
        "CudssSolver": lambda: CudssSolver(precision="double"),
        "solver table": lambda: get_solver("cudss", precision="mixed"),
        "GpuFactorization": lambda: GpuFactorization(A, precision="double"),
        "solve_mixed": lambda: solve_mixed(A, b),
        "pcg_gpu": lambda: pcg_gpu(None, None, None, matvec=lambda v: v),
        "gmres_gpu": lambda: gmres_gpu(None, None, None, matvec=lambda v: v),
        "warm_up": warm_up,
    }
    for name, call in calls.items():
        with pytest.raises(ToolMissingError) as err:
            call()
        assert err.value.code == "tool_missing" and "switched off" in err.value.message and err.value.hint, name


def test_a_factorisation_built_before_the_switch_refuses_to_solve_but_still_frees(monkeypatch):
    A, b = small_system()
    solver = CudssSolver(precision="mixed", threads=8)
    fac = solver.factorize(A)
    assert np.abs(A @ fac.solve_refined(b).x - b).max() <= 1e-9
    monkeypatch.setenv("FEA_GPU_DEVICE", "none")
    settings.cache_clear()
    try:
        with cp.cuda.Device(fac.device):
            bg = cp.asarray(b)
            for call in (lambda: fac.solve(b), lambda: fac.solve_refined(b), lambda: fac.apply_gpu(bg), lambda: fac.matvec_gpu(bg),
                         lambda: fac.refactorize(A), lambda: solver.factorize(A), lambda: solver.solve(A, b),
                         lambda: solve_mixed(A, b, factorization=fac)):  # fmt: skip
                with pytest.raises(ToolMissingError) as err:
                    call()
                assert err.value.code == "tool_missing"
        solver.close()  # cleaning up is always allowed
        fac.free()
    finally:
        monkeypatch.undo()
        settings.cache_clear()
    with CudssSolver(precision="double", threads=8) as again:  # and the switch back on works in the same process
        assert np.abs(A @ again.solve(A, b).x - b).max() <= 1e-9


def test_cuda_and_none_both_mean_the_configured_card():
    A, b = small_system()
    configured = resolve_device()  # card 0 when the configured card does not exist on this machine
    if settings().gpu_device < warp().get_cuda_device_count():
        assert configured == settings().gpu_device
    for device in (None, "cuda", f"cuda:{configured}", configured):
        with CudssSolver(device=device, precision="double", threads=8) as solver:
            assert solver.device == configured
            with solver.factorize(A) as fac:
                assert fac.device == configured and fac.stats["device"] == configured


def test_a_configured_card_that_does_not_exist_means_card_0():
    """One card and no machine.toml: the configured card is 1, which is not there. ``None`` and "cuda" then mean card 0."""
    A, b = small_system()
    missing = warp().get_cuda_device_count()  # one past the last card of this machine
    with pytest.MonkeyPatch.context() as patch:
        patch.setenv("FEA_GPU_DEVICE", str(missing))
        settings.cache_clear()
        try:
            assert settings().gpu_device == missing and resolve_device() == 0
            for device in (None, "cuda"):
                with CudssSolver(device=device, precision="double", threads=8) as solver, solver.factorize(A) as fac:
                    assert solver.device == fac.device == fac.stats["device"] == 0
                    assert np.abs(A @ fac.solve(b) - b).max() <= 1e-9
            for device in (missing, f"cuda:{missing}"):  # a card named in the call must exist
                with pytest.raises(InputError):
                    CudssSolver(device=device, precision="double")
        finally:
            patch.undo()
            settings.cache_clear()
