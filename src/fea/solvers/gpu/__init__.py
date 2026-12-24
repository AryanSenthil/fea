"""GPU direct solver: cuDSS factorisations with a float64 Krylov loop for mixed precision.

Public surface:

* ``CudssSolver``: the ``cudss`` entry of ``fea.solvers.base.SOLVER_FACTORIES``.
* ``GpuFactorization``: a factor that lives on the GPU (host and device-level solves, refactorize, stats).
* ``solve_mixed``: float32 factor + float64 PCG/GMRES in one call.
* ``pcg_gpu``, ``gmres_gpu``, ``KrylovResult``: the float64 loops on CuPy arrays.
* ``warm_up``: pays the one-off start-up cost (library loads, CUDA context, kernels) before the first real solve.

With GPU use switched off for the process (``FEA_GPU_DEVICE=none``) importing this package, and every entry
point of it, raises the shared ``ToolMissingError`` of ``fea.core.gpu`` and loads neither CuPy nor nvmath.
"""

from fea.core.errors import ToolMissingError
from fea.core.gpu import cupy as _load_cupy

_load_cupy()  # the shared loader: applies the runtime environment (device order) before CuPy or nvmath load

try:
    from fea.solvers.gpu.factorization import CudssSolver, GpuFactorization, matrix_type_for, warm_up
    from fea.solvers.gpu.krylov import KrylovResult, gmres_gpu, pcg_gpu
    from fea.solvers.gpu.mixed import solve_mixed
except ImportError as exc:  # CuPy, nvmath or the CUDA libraries are missing
    raise ToolMissingError(
        f"the GPU solver cannot load: {exc}", hint="install cupy-cuda13x, nvmath-python[cu13] and an NVIDIA driver, or use a CPU solver"
    ) from exc

__all__ = ["CudssSolver", "GpuFactorization", "KrylovResult", "gmres_gpu", "matrix_type_for", "pcg_gpu", "solve_mixed", "warm_up"]
