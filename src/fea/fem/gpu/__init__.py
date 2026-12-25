"""GPU assembly of TET10 matrices with NVIDIA Warp kernels and CuPy sparse output.

Importing this package does not load Warp or CuPy; the first call does, after the engine's runtime
environment is applied.
"""

from fea.fem.gpu.assembly import (
    assemble_capacity,
    assemble_conductivity,
    assemble_geometric_stiffness,
    assemble_mass,
    assemble_stiffness,
    element_matrices,
)
from fea.fem.gpu.memory import MemoryEstimate, estimate_device_memory
from fea.fem.gpu.pattern import GpuPattern
from fea.fem.gpu.runtime import release_device_memory

__all__ = [
    "GpuPattern",
    "MemoryEstimate",
    "assemble_capacity",
    "assemble_conductivity",
    "assemble_geometric_stiffness",
    "assemble_mass",
    "assemble_stiffness",
    "element_matrices",
    "estimate_device_memory",
    "release_device_memory",
]
