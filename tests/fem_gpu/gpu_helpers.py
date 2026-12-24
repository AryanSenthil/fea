"""Helpers for the GPU assembly tests: curved meshes, the scikit-fem reference and its dof map."""

from __future__ import annotations

import numpy as np
import scipy.sparse as sp

from fea.core.mesh import Mesh
from fea.core.testing import box_mesh


def with_nodes(mesh: Mesh, nodes: np.ndarray, tet_body: np.ndarray | None = None) -> Mesh:
    """A mesh with the same connectivity and new coordinates (and optionally new body ids)."""
    return Mesh(nodes=nodes, tets=mesh.tets, tet_body=mesh.tet_body if tet_body is None else tet_body, tris=mesh.tris,
                tri_face=mesh.tri_face, tri_tet=mesh.tri_tet, tri_local=mesh.tri_local, meta=dict(mesh.meta))  # fmt: skip


def curved(mesh: Mesh, amplitude: float = 0.05) -> Mesh:
    """Warp every node with a smooth nonlinear map, so edges bend and mid-edge nodes leave the chords."""
    x = mesh.nodes
    size = np.ptp(x, axis=0).max()
    s = x / size
    shift = np.column_stack([np.sin(2.0 * s[:, 1]) * s[:, 2], s[:, 0] ** 2, np.cos(s[:, 0] + s[:, 1]) - 1.0])
    out = with_nodes(mesh, x + amplitude * size * shift)
    out.validate()
    return out


def straight_mesh() -> Mesh:
    return box_mesh(size=(0.3, 0.2, 0.25), divisions=(3, 2, 2))


def two_body_mesh() -> Mesh:
    """The straight box split at mid length into bodies 1 and 2."""
    mesh = straight_mesh()
    centroid_x = mesh.nodes[mesh.tets[:, :4]].mean(axis=1)[:, 0]
    return with_nodes(mesh, mesh.nodes, np.where(centroid_x < 0.15, 1, 2).astype(np.int32))


def rel_diff(a, b) -> float:
    """Largest absolute difference divided by the largest absolute reference value."""
    d = abs(a - b)
    scale = abs(b).max()
    return float(d.max() / scale)


def rigid_modes(nodes: np.ndarray) -> np.ndarray:
    """(3n, 6) rigid translations and rotations about the centroid."""
    d = nodes - nodes.mean(axis=0)
    r = np.zeros((3 * len(nodes), 6))
    for k in range(3):
        r[k::3, k] = 1.0
    r[1::3, 3], r[2::3, 3] = -d[:, 2], d[:, 1]
    r[0::3, 4], r[2::3, 4] = d[:, 2], -d[:, 0]
    r[0::3, 5], r[1::3, 5] = -d[:, 1], d[:, 0]
    return r


# ----------------------------------------------------------------------- scikit-fem
def skfem_basis(mesh: Mesh, rule: tuple[np.ndarray, np.ndarray], *, vector: bool, elements=None):
    """A scikit-fem ``ElementTetP2`` basis on an isoparametric ``MeshTet2`` built from our nodes and tets.

    scikit-fem renumbers the nodes (corners first, then its own edge numbering); use
    ``skfem_dof_map`` to translate. The quadrature is ours, so both sides integrate identically.
    """
    from skfem import Basis, ElementTetP2, ElementVector, MeshTet2

    sk_mesh = MeshTet2(doflocs=mesh.nodes.T.copy(), t=mesh.tets.T.copy())
    element = ElementVector(ElementTetP2()) if vector else ElementTetP2()
    points, weights = rule
    return Basis(sk_mesh, element, quadrature=(points.T.copy(), weights.copy()), elements=elements)


def skfem_dof_map(basis, mesh: Mesh, *, vector: bool) -> np.ndarray:
    """``perm[skfem global dof] = our global dof``, derived from the element dof tables and checked.

    scikit-fem's local P2 order is corners 0-3 then edges (0,1) (1,2) (0,2) (0,3) (1,3) (2,3), the
    same as ``fea.core.mesh``; ``ElementVector`` numbers local dofs 3 * local node + component, as
    we do. Both statements are verified here through the dof coordinates, not assumed.
    """
    sk = basis.element_dofs  # (10 or 30, n_elements): scikit-fem global dof of each local dof
    comps = 3 if vector else 1
    ours = (comps * mesh.tets[:, :, None] + np.arange(comps)).reshape(mesh.n_tets, 10 * comps).T
    if basis.tind is not None:
        ours = ours[:, basis.tind]
    perm = np.full(basis.N, -1, dtype=np.int64)
    perm[sk.ravel()] = ours.ravel()
    used = perm >= 0
    assert np.array_equal(perm[sk], ours), "an element disagrees about the scikit-fem to engine dof map"
    assert len(np.unique(perm[used])) == used.sum(), "the dof map is not one to one"
    # scikit-fem's dof coordinates must be our node coordinates under the map
    assert np.array_equal(basis.doflocs[:, used].T, mesh.nodes[perm[used] // comps])
    return perm


def skfem_matrix(form, basis, perm: np.ndarray, shape: tuple[int, int]) -> sp.csr_matrix:
    """Assemble a scikit-fem form and renumber it to our dofs (explicit zeros removed by scikit-fem)."""
    coo = form.assemble(basis).tocoo()
    out = sp.coo_matrix((coo.data, (perm[coo.row], perm[coo.col])), shape=shape).tocsr()
    out.sum_duplicates()
    out.sort_indices()
    return out


def peak_memory_hook():
    """A CuPy memory hook that tracks the bytes held by live arrays: ``.peak`` is the high-water mark.

    Use as ``with peak_memory_hook() as hook: ...``. It counts arrays allocated inside the block, so
    add what was already on the device (for example ``GpuPattern.nbytes``) to compare with an estimate.
    """
    import cupy as cp

    class _Peak(cp.cuda.MemoryHook):
        name = "PeakMemory"

        def __init__(self):
            self.used = 0
            self.peak = 0

        def malloc_postprocess(self, **kwargs):
            self.used += kwargs["mem_size"]
            self.peak = max(self.peak, self.used)

        def free_postprocess(self, **kwargs):
            self.used -= kwargs["mem_size"]

    return _Peak()
