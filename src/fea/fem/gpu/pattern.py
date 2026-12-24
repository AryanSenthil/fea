"""The sparsity pattern of a TET10 mesh on the GPU and the map from element entries to matrix slots.

A pattern depends only on the connectivity (``mesh.tets``) and the node count. Build it once and
pass it to every assembly on that topology: new node coordinates or materials then cost one element
kernel and one gather, with no sorting.

Storage is at node level. Block ``k`` of node row ``i`` is the pair (i, cols[k]); the three matrix
layouts are derived from it without another map:

* ``"node"``  (n, n), one value per block: thermal matrices.
* ``"full3"`` (3n, 3n), a dense 3x3 per block: stiffness. Row ``3i+a`` starts at
  ``9*rowptr[i] + 3*a*m_i`` (``m_i`` blocks in node row i) and holds columns ``3j+b`` in order.
* ``"diag3"`` (3n, 3n), only (3i+c, 3j+c): mass and geometric stiffness. Row ``3i+c`` starts at
  ``3*rowptr[i] + c*m_i``.

All three have both triangles and sorted column indices.

The gather lists are stored per element chunk: for every block a chunk touches, the element entries
(``element_in_chunk * 100 + a * 10 + b``) that add to it, in ascending order.
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from fea.core.errors import InputError, MeshError, SolverError
from fea.core.gpu import cupy, device_name, resolve_device, warp
from fea.core.mesh import Mesh
from fea.fem.gpu.kernels import structure_kernels
from fea.fem.gpu.runtime import require_memory, synchronize

log = logging.getLogger(__name__)

#: Elements processed per kernel launch. Bounds the scratch memory: one chunk of float64 element
#: stiffness is 131072 * 7200 bytes = 0.94 GB.
DEFAULT_CHUNK_ELEMENTS = 131072
#: Element entries of a chunk are numbered with 32-bit integers (100 per element).
MAX_CHUNK_ELEMENTS = 20_000_000
#: Blocks (node pairs) per node assumed before the pattern exists. Measured: about 28 on tet meshes.
BLOCKS_PER_NODE_ESTIMATE = 30
#: Largest number of stored values: CuPy and SciPy CSR use 32-bit column indices and row pointers.
MAX_NNZ = 2**31 - 1

LAYOUTS = {"node": (1, 1), "full3": (3, 9), "diag3": (3, 3)}  # layout -> (dofs per node, values per block)


@dataclass(eq=False)
class _Chunk:
    """Gather lists of one element chunk [e0, e1)."""

    e0: int
    e1: int
    slot: Any  # (nt,) int32 blocks touched by the chunk, ascending
    off: Any  # (nt + 1,) int32 offsets into ent
    ent: Any  # ((e1 - e0) * 100,) int32 element entries grouped by block


def pattern_bytes(n_tets: int, n_nodes: int, n_blocks: int, chunk_elements: int = DEFAULT_CHUNK_ELEMENTS) -> int:
    """Upper bound of the device bytes a built pattern holds (exact value: ``GpuPattern.nbytes``)."""
    n_chunks = max(1, -(-n_tets // chunk_elements))
    touched = min(100 * n_tets, n_chunks * n_blocks)  # blocks touched, summed over chunks
    return 40 * n_tets + 4 * (n_nodes + 1) + 4 * n_blocks + 400 * n_tets + 8 * touched + 4 * n_chunks


def pattern_build_bytes(n_tets: int, n_nodes: int, n_blocks: int, chunk_elements: int = DEFAULT_CHUNK_ELEMENTS) -> int:
    """Peak device bytes while a pattern is built: the pattern, the sorted pair keys and one chunk of sort buffers."""
    chunk = min(n_tets, chunk_elements)
    keys = 8 * n_blocks * 3  # chunk-unique keys, their concatenation, and the sort buffer
    work = 800 * chunk * 5  # keys, slots, combined keys, sort buffer, masks
    return pattern_bytes(n_tets, n_nodes, n_blocks, chunk_elements) + keys + work


@dataclass(eq=False)
class GpuPattern:
    """Sparsity pattern and element-entry to slot map of one mesh topology on one GPU."""

    device: int
    n_nodes: int
    n_tets: int
    n_blocks: int
    chunk_elements: int
    host_tets: np.ndarray  # private host copy of the connectivity, to recognise the mesh on reuse
    tets: Any  # (n_tets, 10) int32 on the device
    rowptr: Any  # (n_nodes + 1,) int32
    cols: Any  # (n_blocks,) int32, ascending in each row
    chunks: list[_Chunk] = field(default_factory=list)
    build_seconds: float = 0.0

    # ------------------------------------------------------------------ build
    @classmethod
    def build(
        cls,
        mesh: Mesh,
        *,
        device: int | str | None = None,
        chunk_elements: int = DEFAULT_CHUNK_ELEMENTS,
        memory_limit: int | None = None,
    ) -> GpuPattern:
        """Build the pattern of ``mesh`` on a GPU (sorting is done there with CuPy)."""
        cp = cupy()
        dev = resolve_device(device)
        if not 1 <= chunk_elements <= MAX_CHUNK_ELEMENTS:
            raise InputError(f"chunk_elements must be between 1 and {MAX_CHUNK_ELEMENTS}")
        ne, n = mesh.n_tets, mesh.n_nodes
        if ne == 0:
            raise MeshError("the mesh has no tetrahedra")
        if mesh.tets.min() < 0 or mesh.tets.max() >= n:
            raise MeshError("tets reference nodes that do not exist")
        guess = min(100 * ne, BLOCKS_PER_NODE_ESTIMATE * n)
        require_memory(pattern_build_bytes(ne, n, guess, chunk_elements), dev, what="the sparsity pattern", memory_limit=memory_limit,
                       details={"n_tets": ne, "n_nodes": n})  # fmt: skip
        start = time.perf_counter()
        try:
            with cp.cuda.Device(dev):
                pattern = cls._build_on_device(cp, mesh, dev, chunk_elements)
                cp.get_default_memory_pool().free_all_blocks()  # hand the sort buffers back before values are allocated
        except cp.cuda.memory.OutOfMemoryError as exc:
            with cp.cuda.Device(dev):
                cp.get_default_memory_pool().free_all_blocks()
            raise SolverError(f"GPU {dev} ran out of memory while building the sparsity pattern", code="gpu_out_of_memory",
                              hint="free the GPU, lower chunk_elements, or assemble on the CPU") from exc  # fmt: skip
        synchronize(dev)
        pattern.build_seconds = time.perf_counter() - start
        log.debug("pattern: %d tets, %d nodes, %d blocks, %.3f s, %.1f MiB", ne, n, pattern.n_blocks, pattern.build_seconds, pattern.nbytes / 2**20)
        return pattern

    @classmethod
    def _build_on_device(cls, cp, mesh: Mesh, dev: int, chunk_elements: int) -> GpuPattern:
        ne, n = mesh.n_tets, mesh.n_nodes
        tets = cp.asarray(mesh.tets)
        bounds = [(e0, min(e0 + chunk_elements, ne)) for e0 in range(0, ne, chunk_elements)]

        def pair_keys(e0: int, e1: int):
            t = tets[e0:e1].astype(cp.int64)
            return (t[:, :, None] * n + t[:, None, :]).ravel()  # entry el*100 + a*10 + b -> node pair key

        # Pass 1: the distinct node pairs, sorted by (row, column).
        parts = [_sorted_unique(cp, pair_keys(e0, e1)) for e0, e1 in bounds]
        ukeys = parts[0] if len(parts) == 1 else _sorted_unique(cp, cp.concatenate(parts))
        del parts
        nb = int(ukeys.size)
        rowptr = cp.searchsorted(ukeys, cp.arange(n + 1, dtype=cp.int64) * n).astype(cp.int32)
        cols = (ukeys % n).astype(cp.int32)

        # Pass 2: per chunk, group the element entries by the block they add to.
        chunks = []
        for e0, e1 in bounds:
            m = (e1 - e0) * 100
            combined = cp.searchsorted(ukeys, pair_keys(e0, e1)) * m + cp.arange(m, dtype=cp.int64)
            combined.sort()  # by block, then by entry: one fixed summation order
            block = combined // m
            ent = (combined - block * m).astype(cp.int32)
            del combined
            first = cp.empty(m, dtype=cp.bool_)
            first[0] = True
            first[1:] = block[1:] != block[:-1]
            starts = cp.flatnonzero(first)
            off = cp.empty(int(starts.size) + 1, dtype=cp.int32)
            off[:-1] = starts
            off[-1] = m
            chunks.append(_Chunk(e0=e0, e1=e1, slot=block[starts].astype(cp.int32), off=off, ent=ent))
            del block, first, starts
        del ukeys
        return cls(device=dev, n_nodes=n, n_tets=ne, n_blocks=nb, chunk_elements=chunk_elements,
                   host_tets=mesh.tets.copy(), tets=tets, rowptr=rowptr, cols=cols, chunks=chunks)  # fmt: skip

    # ---------------------------------------------------------------- queries
    def matches(self, mesh: Mesh) -> bool:
        """True if ``mesh`` has exactly the connectivity this pattern was built from."""
        return mesh.n_nodes == self.n_nodes and mesh.tets.shape == self.host_tets.shape and np.array_equal(mesh.tets, self.host_tets)

    def shape(self, layout: str) -> tuple[int, int]:
        """Matrix shape of a layout."""
        size = LAYOUTS[layout][0] * self.n_nodes
        return size, size

    def nnz(self, layout: str) -> int:
        """Stored values of a layout; raises ``SolverError`` if 32-bit indices cannot address them."""
        nnz = LAYOUTS[layout][1] * self.n_blocks
        if nnz > MAX_NNZ:
            raise SolverError(f"the matrix would hold {nnz} values, more than 32-bit CSR indices can address",
                              code="matrix_too_large", hint="split the model or use a coarser mesh")  # fmt: skip
        return nnz

    @property
    def nbytes(self) -> int:
        """Device bytes held by the pattern."""
        arrays = [self.tets, self.rowptr, self.cols]
        for c in self.chunks:
            arrays += [c.slot, c.off, c.ent]
        return int(sum(a.nbytes for a in arrays if a is not None))

    def csr_structure(self, layout: str) -> tuple[Any, Any]:
        """New CuPy ``(indptr, indices)`` int32 arrays of a layout (sorted columns, both triangles)."""
        wp, cp = warp(), cupy()
        self._require_alive()
        nnz = self.nnz(layout)
        with cp.cuda.Device(self.device):
            if layout == "node":
                return self.rowptr.copy(), self.cols.copy()
            indptr = cp.empty(3 * self.n_nodes + 1, dtype=cp.int32)
            indices = cp.empty(nnz, dtype=cp.int32)
            indptr[-1] = nnz
            k = structure_kernels()
            synchronize(self.device)
            wp.launch(k.fill_full3 if layout == "full3" else k.fill_diag3, dim=self.n_nodes,
                      inputs=[self.rowptr, self.cols, indptr, indices], device=device_name(self.device))  # fmt: skip
            synchronize(self.device)
        return indptr, indices

    def free(self) -> None:
        """Drop the device arrays and return their memory to the driver."""
        cp = cupy()
        self.tets = self.rowptr = self.cols = None
        self.chunks = []
        self.host_tets = np.empty((0, 10), dtype=np.int32)
        with cp.cuda.Device(self.device):
            cp.get_default_memory_pool().free_all_blocks()

    def _require_alive(self) -> None:
        if self.tets is None:
            raise InputError("this GpuPattern was freed", hint="build a new one with GpuPattern.build(mesh)")


def _sorted_unique(cp, keys):
    """Sorted distinct values of an int64 array (sorts in place)."""
    keys.sort()
    if keys.size < 2:
        return keys
    keep = cp.empty(keys.size, dtype=cp.bool_)
    keep[0] = True
    keep[1:] = keys[1:] != keys[:-1]
    return keys[keep]
