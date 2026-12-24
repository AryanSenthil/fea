"""Device-memory estimate for GPU assembly, so a mesh that will not fit fails early and clearly."""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np

from fea.core.errors import InputError
from fea.fem.gpu.pattern import (
    BLOCKS_PER_NODE_ESTIMATE,
    DEFAULT_CHUNK_ELEMENTS,
    LAYOUTS,
    pattern_build_bytes,
    pattern_bytes,
)
from fea.fem.gpu.runtime import check_dtype
from fea.fem.shape import (
    CONDUCTIVITY_RULE_POINTS,
    GEOMETRIC_RULE_POINTS,
    MASS_RULE_POINTS,
    STIFFNESS_RULE_POINTS,
)

#: kind -> (matrix layout, scalars per element in the element-matrix scratch, per-element constants)
KINDS = {
    "stiffness": ("full3", 900, 2),
    "conductivity": ("node", 100, 1),
    "mass": ("diag3", 100, 1),
    "geometric": ("diag3", 100, 0),
}
#: kind -> integration points an assembly of that kind uses unless told otherwise
DEFAULT_RULE_POINTS = {
    "stiffness": STIFFNESS_RULE_POINTS,
    "conductivity": CONDUCTIVITY_RULE_POINTS,
    "mass": MASS_RULE_POINTS,
    "geometric": GEOMETRIC_RULE_POINTS,
}


@dataclass(frozen=True)
class MemoryEstimate:
    """Device bytes of one assembly. ``peak_bytes`` is what must be free on the GPU."""

    n_blocks: int  # node pairs in the pattern (estimated unless given)
    nnz: int  # stored matrix values
    pattern_bytes: int  # the reusable pattern
    pattern_build_bytes: int  # peak while the pattern is built (0 when a pattern is supplied)
    values_bytes: int  # matrix values
    structure_bytes: int  # CSR row pointers and column indices
    scratch_bytes: int  # coordinates, element constants and one chunk of element matrices
    peak_bytes: int

    def to_dict(self) -> dict[str, int]:
        return asdict(self)


def estimate_device_memory(
    n_tets: int,
    n_nodes: int,
    *,
    kind: str = "stiffness",
    dtype: str = "float64",
    n_blocks: int | None = None,
    rule_points: int | None = None,
    chunk_elements: int = DEFAULT_CHUNK_ELEMENTS,
    layout: str | None = None,
    have_pattern: bool = False,
) -> MemoryEstimate:
    """Estimate the GPU memory needed to assemble one matrix of a TET10 mesh.

    ``n_blocks`` is the number of node pairs in the pattern (``GpuPattern.n_blocks``); without it the
    estimate assumes ``BLOCKS_PER_NODE_ESTIMATE`` per node, which is an upper bound for usual meshes.
    ``rule_points`` defaults to the size the assembly of that ``kind`` uses (``DEFAULT_RULE_POINTS``).
    """
    if kind not in KINDS:
        raise InputError(f"unknown matrix kind '{kind}'", hint=f"choices: {', '.join(KINDS)}")
    default_layout, entry_scalars, n_constants = KINDS[kind]
    rule_points = rule_points or DEFAULT_RULE_POINTS[kind]
    layout = layout or default_layout
    item = np.dtype(check_dtype(dtype)).itemsize
    nb = int(n_blocks) if n_blocks is not None else min(100 * n_tets, BLOCKS_PER_NODE_ESTIMATE * n_nodes)
    dofs, per_block = LAYOUTS[layout]
    nnz = per_block * nb
    chunk = min(n_tets, chunk_elements)
    pattern = pattern_bytes(n_tets, n_nodes, nb, chunk_elements)
    build = 0 if have_pattern else pattern_build_bytes(n_tets, n_nodes, nb, chunk_elements)
    values = nnz * item
    structure = 4 * nnz + 4 * (dofs * n_nodes + 1)
    scratch = 24 * n_nodes + n_constants * n_tets * item + chunk * item * (rule_points * 31 + entry_scalars)
    if kind == "geometric":
        scratch += chunk * rule_points * 6 * item
    # The element scratch is freed before the CSR structure is built, so the two do not add up.
    peak = max(build, pattern + values + max(scratch, structure))
    return MemoryEstimate(n_blocks=nb, nnz=nnz, pattern_bytes=pattern, pattern_build_bytes=build, values_bytes=values,
                          structure_bytes=structure, scratch_bytes=scratch, peak_bytes=peak)  # fmt: skip
