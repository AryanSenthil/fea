"""Size and speed at about 500k nodes (slow). Prints the numbers; the bounds are loose sanity limits."""

from __future__ import annotations

import time

import numpy as np
import pytest
from test_vtkhdf import analytic_fields

from fea.core.results import ResultStep
from fea.core.testing import box_mesh
from fea.results.vtkhdf import read_step, read_vtkhdf, write_vtkhdf

#: Sanity limits for one static step at ~500k nodes (measured: ~1.3 s write, ~0.3 s read, ~24 MB).
MAX_WRITE_S = 10.0
MAX_READ_S = 5.0


@pytest.mark.slow
def test_500k_nodes_float32_gzip(tmp_path):
    mesh = box_mesh(divisions=(39, 39, 39))  # 493,039 nodes, 355,914 TET10
    assert mesh.n_nodes > 490_000
    f = analytic_fields(mesh.nodes)
    rng = np.random.default_rng(0)
    # 1e-6 relative noise so the low mantissa bits look like solver output, not a smooth formula
    fields = {k: f[k] * (1 + 1e-6 * rng.standard_normal(f[k].shape)) for k in ("displacement", "stress", "strain")}
    steps = [ResultStep(0, "static", 1.0, "load", node_fields=fields)]

    t = time.perf_counter()
    path = write_vtkhdf(tmp_path / "big.vtkhdf", mesh, steps)
    t_write = time.perf_counter() - t
    t = time.perf_counter()
    _, got = read_vtkhdf(path)
    t_read = time.perf_counter() - t
    t = time.perf_counter()
    one = read_step(path, 0, fields=["stress"])
    t_one = time.perf_counter() - t
    from vtkmodules.vtkIOHDF import vtkHDFReader

    t = time.perf_counter()
    r = vtkHDFReader()
    r.SetFileName(str(path))
    r.Update()
    t_vtk = time.perf_counter() - t
    assert r.GetOutputAsDataSet().GetNumberOfPoints() == mesh.n_nodes
    size_mb = path.stat().st_size / 1e6
    raw_mb = (sum(a.size * 4 for a in fields.values()) + mesh.nodes.nbytes + mesh.tets.size * 8) / 1e6
    print(f"\n500k: {mesh.n_nodes} nodes, file {size_mb:.1f} MB (raw {raw_mb:.1f} MB), "
          f"write {t_write:.2f} s, read all {t_read:.2f} s, read stress {t_one:.3f} s, vtkHDFReader {t_vtk:.2f} s")
    for k, a in fields.items():
        np.testing.assert_array_equal(got[0].node_fields[k], a.astype(np.float32))
    np.testing.assert_array_equal(one.node_fields["stress"], fields["stress"].astype(np.float32))
    assert t_write < MAX_WRITE_S and t_read < MAX_READ_S
    assert size_mb < raw_mb
