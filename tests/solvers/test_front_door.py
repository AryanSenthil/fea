"""One front door for matrices from the GPU assembly and from the CPU assembly, and the GPU warm-up.

``solve_linear`` and ``factorize`` take a ``cupyx.scipy.sparse`` CSR matrix (what ``fea.fem.gpu`` returns
with ``out="cupy"``) and a SciPy matrix (the CPU assembly) alike. For a GPU backend the device matrix is used
where it is: it is not downloaded, and its float64 values are not copied. The right-hand side may be a NumPy
or a CuPy array; the answer is a NumPy array. The reference in every comparison is SuperLU on the matrix of
the CPU assembly.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import textwrap

import numpy as np
import pytest
import scipy.sparse as sp

from fea.core.config import settings
from fea.core.materials import get_material
from fea.core.testing import box_mesh
from fea.solvers import api
from fea.solvers.base import relative_residual

#: (rad/s)^2 of the dynamic stiffness K + SHIFT M: makes the unsupported box positive definite.
SHIFT = 1.0e8
TOL = 1e-10


@pytest.fixture(scope="module")
def model():
    mesh = box_mesh(size=(0.3, 0.2, 0.25), divisions=(3, 2, 2))
    return mesh, {1: get_material("steel")}


@pytest.fixture(scope="module")
def cpu_matrices(model):
    from fea.fem.assembly import assemble_mass, assemble_stiffness

    mesh, materials = model
    K, M = sp.csr_array(assemble_stiffness(mesh, materials)), sp.csr_array(assemble_mass(mesh, materials))
    return K, M


@pytest.fixture(scope="module")
def cpu_matrix(cpu_matrices):
    K, M = cpu_matrices
    A = sp.csr_array(K + SHIFT * M)
    A.sort_indices()
    return A


@pytest.fixture(scope="module")
def rhs(cpu_matrix):
    rng = np.random.default_rng(7)
    return cpu_matrix @ rng.standard_normal(cpu_matrix.shape[0])


@pytest.fixture(scope="module")
def reference(cpu_matrix, rhs):
    result = api.solve_linear(cpu_matrix, rhs, backend="superlu", fallback=False)
    assert result.converged
    return result.x


def _need_cudss():
    pytest.importorskip("cupy")
    if api.available_backends().get("cudss") != "ok":
        pytest.skip("cuDSS is not available on this machine")


@pytest.fixture(scope="module")
def gpu_parts(model):
    """K and M from the GPU assembly, both on the stiffness pattern, on the device."""
    _need_cudss()
    from fea.fem import gpu as fem_gpu

    mesh, materials = model
    K = fem_gpu.assemble_stiffness(mesh, materials, out="cupy")
    M = fem_gpu.assemble_mass(mesh, materials, out="cupy", full_blocks=True)
    yield K, M
    fem_gpu.release_device_memory()


def combine(K, M, shift=SHIFT):
    """K + shift M on the device, the way a caller builds it: new values on the shared pattern arrays."""
    import cupyx.scipy.sparse as csp

    return csp.csr_matrix((K.data + shift * M.data, K.indices, K.indptr), shape=K.shape)


@pytest.fixture
def no_matrix_download(monkeypatch):
    """Any download of a device sparse matrix fails the test (``get`` is the one way to the host; ``toarray``
    of a cupyx matrix stays on the device)."""
    import cupyx.scipy.sparse as csp

    def refuse(self, *args, **kwargs):
        raise AssertionError(f"a device matrix of shape {self.shape} was downloaded to the host")

    for cls in (csp.csr_matrix, csp.csc_matrix, csp.coo_matrix):
        monkeypatch.setattr(cls, "get", refuse)


def close(x, reference, rtol=1e-8) -> bool:
    return bool(np.linalg.norm(x - reference) <= rtol * np.linalg.norm(reference))


# ------------------------------------------------------------------------ GPU and CPU assembly outputs


@pytest.mark.gpu
@pytest.mark.parametrize("precision", ["mixed", "emulated", "double"])
def test_gpu_and_cpu_assembly_outputs_give_the_same_answer(precision, gpu_parts, cpu_matrix, rhs, reference):
    A_dev = combine(*gpu_parts)
    assert type(A_dev).__module__.startswith("cupyx") and A_dev.dtype == np.float64
    from_gpu = api.solve_linear(A_dev, rhs, backend="cudss", precision=precision, fallback=False)
    from_cpu = api.solve_linear(cpu_matrix, rhs, backend="cudss", precision=precision, fallback=False)
    for result in (from_gpu, from_cpu):
        assert result.converged and result.backend == "cudss" and result.fallback_from is None
        assert isinstance(result.x, np.ndarray) and result.x.dtype == np.float64
        assert close(result.x, reference)
        assert relative_residual(cpu_matrix, result.x, rhs) <= TOL  # against the CPU assembly's matrix, on the host
    assert close(from_gpu.x, from_cpu.x, rtol=1e-9)


@pytest.mark.gpu
def test_a_device_matrix_is_used_where_it_is(gpu_parts, rhs, reference, no_matrix_download):
    A_dev = combine(*gpu_parts)
    values, columns, rows = A_dev.data.data.ptr, A_dev.indices.data.ptr, A_dev.indptr.data.ptr
    with api.factorize(A_dev, backend="cudss", fallback=False) as system:
        held = system._matrix
        assert held.on_device and held._host is None
        # by reference: the dispatcher made no copy of the values or of the pattern on the device
        assert (held.native.data.data.ptr, held.native.indices.data.ptr, held.native.indptr.data.ptr) == (values, columns, rows)
        for scale in (1.0, -3.0):
            result = system.solve(scale * rhs)
            assert result.converged and close(result.x, scale * reference)
        assert held._host is None  # measuring the answers did not need the host matrix either
    one_call = api.solve_linear(A_dev, rhs, backend="cudss", fallback=False)
    assert one_call.converged and close(one_call.x, reference)
    assert (A_dev.data.data.ptr, A_dev.indices.data.ptr, A_dev.indptr.data.ptr) == (values, columns, rows)  # untouched


@pytest.mark.gpu
def test_the_right_hand_side_may_be_on_the_device(gpu_parts, cpu_matrix, rhs, reference, no_matrix_download):
    import cupy as cp

    A_dev = combine(*gpu_parts)
    with A_dev.data.device:
        b_dev = cp.asarray(rhs)
        block_dev = cp.asarray(np.column_stack([rhs, -2.0 * rhs, 0.5 * rhs]))
    host = api.solve_linear(A_dev, rhs, backend="cudss", fallback=False)
    device = api.solve_linear(A_dev, b_dev, backend="cudss", fallback=False)
    assert device.converged and isinstance(device.x, np.ndarray) and close(device.x, reference)
    assert close(device.x, host.x)  # the same system; two mixed-precision solves agree to the tolerance, not bit for bit
    block = api.solve_linear(A_dev, block_dev, backend="cudss", fallback=False)
    assert block.converged and block.x.shape == (rhs.size, 3) and isinstance(block.x, np.ndarray)
    for k, scale in enumerate((1.0, -2.0, 0.5)):
        assert close(block.x[:, k], scale * reference)
    with api.factorize(A_dev, backend="cudss", fallback=False) as system:
        assert close(system.solve(b_dev).x, reference)
    on_cpu = api.solve_linear(cpu_matrix, b_dev, backend="superlu", fallback=False)  # a CPU backend takes it too
    assert on_cpu.converged and close(on_cpu.x, reference, rtol=1e-12)


@pytest.mark.gpu
def test_new_values_on_the_device_keep_the_analysis(gpu_parts, cpu_matrices, rhs, no_matrix_download):
    K, M = cpu_matrices
    A_new_cpu = sp.csr_array(K + 4.0 * SHIFT * M)
    expected = api.solve_linear(A_new_cpu, rhs, backend="superlu", fallback=False).x
    with api.factorize(combine(*gpu_parts), backend="cudss", fallback=False) as system:
        system.refactorize(combine(*gpu_parts, shift=4.0 * SHIFT))  # the same index arrays, new values
        result = system.solve(rhs)
        assert result.converged and close(result.x, expected)
        assert result.stats["refactorize"]["mode"] == "analysis_reused" and system._matrix._host is None


@pytest.mark.gpu
def test_a_single_precision_device_matrix_is_widened_on_the_device(model, rhs, no_matrix_download):
    _need_cudss()
    import cupy as cp

    from fea.fem import gpu as fem_gpu

    mesh, materials = model
    K = fem_gpu.assemble_stiffness(mesh, materials, out="cupy", dtype="float32")
    M = fem_gpu.assemble_mass(mesh, materials, out="cupy", dtype="float32", full_blocks=True)
    A32 = combine(K, M)
    assert A32.dtype == np.float32
    result = api.solve_linear(A32, rhs, backend="cudss", fallback=False)
    assert result.converged
    with A32.data.device:  # the float32 matrix, as float64, is the system that was solved: checked on the device
        A64 = A32.astype(cp.float64)
        b = cp.asarray(rhs)
        residual = float(cp.linalg.norm(b - A64 @ cp.asarray(result.x)) / cp.linalg.norm(b))
    assert residual <= TOL and A32.dtype == np.float32  # and the caller's matrix is still float32


@pytest.mark.gpu
def test_a_device_matrix_reaches_a_cpu_backend_with_one_download(gpu_parts, rhs, reference):
    import cupyx.scipy.sparse as csp

    A_dev = combine(*gpu_parts)
    downloads: list[tuple] = []
    original = csp.csr_matrix.get
    try:
        csp.csr_matrix.get = lambda self, *a, **k: downloads.append(self.shape) or original(self, *a, **k)
        with api.factorize(A_dev, backend="superlu", fallback=False) as system:
            for scale in (1.0, 2.0, 3.0):
                result = system.solve(scale * rhs)
                assert result.converged and result.backend == "superlu" and close(result.x, scale * reference)
    finally:
        csp.csr_matrix.get = original
    assert downloads == [A_dev.shape]  # once, for the factorization; not again for the solves


# ----------------------------------------------------------------------------------------- warm-up


def test_warm_up_does_nothing_without_a_gpu(monkeypatch):
    monkeypatch.setattr(api, "gpu_present", lambda: False)
    loaded = set(sys.modules)
    assert api.warm_up() == {} and api.warm_up("cuda:1") == {} and api.warm_up(device=0) == {}
    new = {m.split(".")[0] for m in set(sys.modules) - loaded}
    assert not new & {"cupy", "nvmath", "warp"} and "fea.solvers.gpu" not in set(sys.modules) - loaded


def test_warm_up_passes_the_device_on_and_returns_the_timings(monkeypatch):
    import types

    seen: list = []
    fake = types.ModuleType("fea.solvers.gpu")
    fake.warm_up = lambda device=None: seen.append(device) or {"total": 1.5, "mixed": 0.5}
    monkeypatch.setitem(sys.modules, "fea.solvers.gpu", fake)
    monkeypatch.setattr(api, "gpu_present", lambda: True)
    assert api.warm_up() == {"total": 1.5, "mixed": 0.5}
    assert api.warm_up("cuda:1") == {"total": 1.5, "mixed": 0.5} and api.warm_up(device=0)
    assert seen == [None, "cuda:1", 0]


def test_warm_up_is_quiet_when_the_gpu_libraries_are_missing(monkeypatch):
    monkeypatch.setattr(api, "gpu_present", lambda: True)
    monkeypatch.setitem(sys.modules, "fea.solvers.gpu", None)  # importing it now raises ImportError
    assert api.warm_up() == {}


def test_warm_up_is_quiet_when_the_warm_up_itself_finds_a_tool_missing(monkeypatch, caplog):
    """The libraries import, but the first solve refuses one: the caller gets an empty dict and the log the reason."""
    import logging
    import types

    from fea.core.errors import SolverError, ToolMissingError

    def refuse(error):
        def run(device=None):
            raise error
        return run

    fake = types.ModuleType("fea.solvers.gpu")
    monkeypatch.setitem(sys.modules, "fea.solvers.gpu", fake)
    monkeypatch.setattr(api, "gpu_present", lambda: True)
    fake.warm_up = refuse(ToolMissingError("this library cannot be used"))
    with caplog.at_level(logging.INFO, logger=api.__name__):
        assert api.warm_up() == {}
    assert "GPU solver warm-up skipped: tool_missing: this library cannot be used" in caplog.text
    fake.warm_up = refuse(SolverError("a real failure"))  # anything else is not hidden
    with pytest.raises(SolverError, match="a real failure"):
        api.warm_up()


@pytest.mark.gpu
def test_warm_up_runs_on_the_gpu():
    _need_cudss()
    timings = api.warm_up()
    assert timings["total"] > 0.0 and {"mixed", "emulated", "double"} <= set(timings)
    assert all(isinstance(v, float) and v >= 0.0 for v in timings.values())
    again = api.warm_up()
    assert again["total"] < max(2.0, timings["total"])  # the second time nothing is left to load


def test_warm_up_in_a_process_with_the_gpu_switched_off_loads_nothing():
    """``FEA_GPU_DEVICE=none`` in a child process: ``warm_up()`` returns an empty dict and no GPU library is loaded."""
    from fea.core import gpu as core_gpu

    if not hasattr(core_gpu, "gpu_allowed"):
        pytest.skip("fea.core.gpu has no gpu_allowed(): the off switch has not landed")
    code = textwrap.dedent(
        """
        import json, sys
        sys.path.insert(0, sys.argv[1])
        from fea.core.config import apply_runtime_env
        apply_runtime_env()
        from fea.solvers import api
        out = api.warm_up()
        print(json.dumps({
            "warm_up": out, "gpu_present": api.gpu_present(),
            "gpu_modules": sorted(m for m in ("cupy", "warp", "nvmath", "pynvml", "fea.solvers.gpu") if m in sys.modules),
        }), flush=True)
        """
    )
    env = {**os.environ, "FEA_GPU_DEVICE": "none"}
    done = subprocess.run([sys.executable, "-c", code, str(settings().root / "src")], capture_output=True, text=True, env=env, timeout=300)
    assert done.returncode == 0, done.stderr[-2000:]
    out = json.loads(done.stdout.strip().splitlines()[-1])
    assert out == {"warm_up": {}, "gpu_present": False, "gpu_modules": []}
