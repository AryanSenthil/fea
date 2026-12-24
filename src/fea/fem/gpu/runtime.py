"""Device memory and synchronisation for GPU assembly. Warp, CuPy and the device come from ``fea.core.gpu``."""

from __future__ import annotations

from typing import Any

from fea.core.errors import InputError, SolverError
from fea.core.gpu import cupy, device_name, resolve_device, warp

#: Share of the free device memory an assembly may plan to use; the rest is headroom for other work.
MEMORY_SAFETY_FACTOR = 0.9

DTYPES = ("float64", "float32")


def check_dtype(dtype: Any) -> str:
    """Normalise ``dtype`` to ``"float64"`` or ``"float32"``."""
    import numpy as np

    try:
        name = np.dtype(dtype).name
    except TypeError:
        name = str(dtype)
    if name not in DTYPES:
        raise InputError(f"dtype must be float64 or float32, got {dtype!r}")
    return name


def free_device_memory(device: int) -> int:
    """Bytes this process can still allocate on the device: free device memory plus idle CuPy pool blocks."""
    cp = cupy()
    with cp.cuda.Device(device):
        free, _total = cp.cuda.Device(device).mem_info
        return int(free) + int(cp.get_default_memory_pool().free_bytes())


def require_memory(needed: int, device: int, *, what: str, memory_limit: int | None = None, details: dict | None = None) -> None:
    """Raise ``SolverError`` (code ``gpu_out_of_memory``) if ``needed`` bytes will not fit on the device."""
    available = free_device_memory(device) * MEMORY_SAFETY_FACTOR if memory_limit is None else float(memory_limit)
    if needed > available:
        info = {"needed_bytes": int(needed), "available_bytes": int(available), "device": device, **(details or {})}
        raise SolverError(
            f"{what} needs about {needed / 2**30:.2f} GiB on GPU {device} but only {available / 2**30:.2f} GiB may be used",
            code="gpu_out_of_memory",
            hint="assemble on the CPU (fea.fem.assembly), use dtype='float32', lower chunk_elements, or free the GPU",
            details=info,
        )


def release_device_memory(device: int | str | None = None) -> None:
    """Return idle CuPy pool blocks on the device to the driver so other processes can use them."""
    cp = cupy()
    with cp.cuda.Device(resolve_device(device)):
        cp.get_default_memory_pool().free_all_blocks()


def synchronize(device: int) -> None:
    """Wait for every queued Warp and CuPy operation on the device (they use different CUDA streams)."""
    cp = cupy()
    warp().synchronize_device(device_name(device))
    with cp.cuda.Device(device):
        cp.cuda.get_current_stream().synchronize()
