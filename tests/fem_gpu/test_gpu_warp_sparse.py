"""Independent check of the pattern and gather: the same element matrices summed by ``warp.sparse``."""

import numpy as np
import pytest
import scipy.sparse as sp
from gpu_helpers import curved

from fea.core.config import settings
from fea.core.testing import box_mesh
from fea.fem.gpu import assemble_stiffness, element_matrices

pytestmark = pytest.mark.gpu


def test_stiffness_equals_warp_sparse_bsr_assembly(steel):
    """Warp's BSR triplet assembly sums duplicates in triplet order, as our gather does: equal bit for bit."""
    import warp as wp
    import warp.sparse as wps

    mesh = curved(box_mesh(divisions=(8, 8, 8)))  # 3072 elements
    ne, n = mesh.n_tets, mesh.n_nodes
    ke = element_matrices(mesh, "stiffness", materials=steel)
    blocks = ke.reshape(ne, 10, 3, 10, 3).transpose(0, 1, 3, 2, 4).reshape(ne * 100, 3, 3)
    device = f"cuda:{settings().gpu_device}"
    rows = wp.array(np.repeat(mesh.tets, 10, axis=1).ravel(), dtype=wp.int32, device=device)
    cols = wp.array(np.tile(mesh.tets, (1, 10)).ravel(), dtype=wp.int32, device=device)
    values = wp.array(np.ascontiguousarray(blocks), dtype=wp.mat33d, device=device)
    bsr = wps.bsr_zeros(n, n, wp.mat33d, device=device)
    wps.bsr_set_from_triplets(bsr, rows, cols, values, prune_numerical_zeros=False)
    nnz = bsr.nnz_sync()
    reference = sp.bsr_matrix(
        (bsr.values.numpy()[:nnz], bsr.columns.numpy()[:nnz], bsr.offsets.numpy()[: n + 1]), shape=(3 * n, 3 * n)
    ).tocsr()
    reference.sort_indices()
    K = assemble_stiffness(mesh, steel, chunk_elements=1000)
    assert np.array_equal(K.indptr, reference.indptr) and np.array_equal(K.indices, reference.indices)
    assert abs(K - reference).max() <= 1e-14 * abs(reference).max()
