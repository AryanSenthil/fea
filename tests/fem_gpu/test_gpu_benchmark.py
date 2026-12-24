"""Large assemblies (about 100k, 500k and 1M elements): timing split, peak device memory, and sanity at scale.

Marked ``slow``. Run with ``-m slow -s`` to see the table. Limits are loose guards against a
regression of an order of magnitude, not performance targets; the measured numbers are in the report.
"""

import time

import numpy as np
import pytest
from gpu_helpers import peak_memory_hook, rigid_modes

from fea.core.config import settings
from fea.core.materials import get_material
from fea.core.testing import box_mesh
from fea.fem.gpu import GpuPattern, assemble_stiffness, estimate_device_memory, release_device_memory

pytestmark = [pytest.mark.gpu, pytest.mark.slow]

#: Loose ceilings per million elements (seconds), far above what the A6000 measures.
PATTERN_S_PER_MILLION = 5.0
KERNELS_S_PER_MILLION = {"float64": 2.0, "float32": 1.0}


@pytest.mark.parametrize("divisions", [26, 44, 55])  # 105456, 511104 and 998250 elements
def test_large_assembly(divisions):
    import cupy as cp

    device = settings().gpu_device
    mesh = box_mesh(divisions=(divisions,) * 3)
    steel = {1: get_material("steel")}
    millions = mesh.n_tets / 1e6
    release_device_memory(device)
    with cp.cuda.Device(device):
        with peak_memory_hook() as hook:
            pattern = GpuPattern.build(mesh, device=device)
        pattern_peak = hook.peak
        try:
            assert pattern.build_seconds < max(1.0, PATTERN_S_PER_MILLION * millions)
            a_priori = estimate_device_memory(mesh.n_tets, mesh.n_nodes)
            assert pattern_peak <= a_priori.pattern_build_bytes and pattern.nbytes <= a_priori.pattern_bytes
            line = [f"{mesh.n_tets} tets, {mesh.n_dof} dof, {9 * pattern.n_blocks} nnz: pattern {pattern.build_seconds:.3f} s, "
                    f"{pattern.nbytes / 2**30:.2f} GiB kept, {pattern_peak / 2**30:.2f} GiB build peak"]  # fmt: skip
            for dtype in ("float64", "float32"):
                release_device_memory(device)
                stats: dict = {}
                with peak_memory_hook() as hook:
                    K = assemble_stiffness(mesh, steel, pattern=pattern, dtype=dtype, out="cupy", stats=stats)
                peak = hook.peak + pattern.nbytes  # live device bytes at the high-water mark
                kernels_s, structure_s = stats["kernels_s"], stats["structure_s"]
                estimate = estimate_device_memory(mesh.n_tets, mesh.n_nodes, dtype=dtype, n_blocks=pattern.n_blocks)
                assert kernels_s < max(0.5, KERNELS_S_PER_MILLION[dtype] * millions)
                assert 0.5 * estimate.peak_bytes < peak <= 1.05 * estimate.peak_bytes < 8 * 2**30
                # symmetry and rigid modes through products on the device
                rng = cp.random.default_rng(0)
                x, y = rng.standard_normal(mesh.n_dof), rng.standard_normal(mesh.n_dof)
                x, y = x.astype(K.dtype), y.astype(K.dtype)
                kx, ky = K @ x, K @ y
                eps = 1e-12 if dtype == "float64" else 1e-4
                assert abs(float(y @ kx) - float(x @ ky)) <= eps * float(cp.linalg.norm(kx) * cp.linalg.norm(y))
                R = cp.asarray(rigid_modes(mesh.nodes).astype(K.dtype))
                residual = float(abs(K @ R).max()) / (float(abs(K.data).max()) * float(abs(R).max()))
                assert residual < (1e-12 if dtype == "float64" else 1e-4)
                del x, y, kx, ky, R
                t = time.perf_counter()
                host = K.get()
                download = time.perf_counter() - t
                assert host.nnz == 9 * pattern.n_blocks
                del K
                release_device_memory(device)
                # a second run on the same pattern must agree to the last bit
                again = assemble_stiffness(mesh, steel, pattern=pattern, dtype=dtype, out="cupy", stats=stats)
                kernels_s = min(kernels_s, stats["kernels_s"])
                assert np.array_equal(host.data, again.data.get()), "two runs differ"
                del again, host
                line.append(f"{dtype}: kernels {kernels_s:.4f} s, structure {structure_s:.4f} s, download {download:.2f} s, "
                            f"peak {peak / 2**30:.2f} GiB (estimate {estimate.peak_bytes / 2**30:.2f}), rigid residual {residual:.1e}")  # fmt: skip
            print("\n" + "\n  ".join(line))
        finally:
            pattern.free()
            release_device_memory(device)
