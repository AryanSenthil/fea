"""The Warp backend of the mesh quality engine agrees with the numpy backend."""

from __future__ import annotations

import numpy as np
import pytest

from fea.core.testing import box_mesh
from fea.mesh import quality as q

pytestmark = pytest.mark.gpu


def _curved_with_bad_elements():
    m = box_mesh((1.0, 2.0, 0.5), (6, 8, 4))
    rng = np.random.default_rng(2)
    mid = np.unique(m.tets[:, 4:])
    m.nodes[mid] += 0.025 * rng.standard_normal((mid.size, 3))  # curved; a few elements fold
    m.tets[3] = m.tets[3][[0, 2, 1, 3, 6, 5, 4, 7, 9, 8]]  # one mirrored element
    return m


@pytest.mark.parametrize("subdivide", [0, 1, 2])
def test_gpu_matches_cpu_to_1e_12(subdivide):
    pytest.importorskip("warp")
    m = _curved_with_bad_elements()
    c = q.raw_measures(m, subdivide=subdivide, backend="cpu", threads=1)
    g = q.raw_measures(m, subdivide=subdivide, backend="gpu")
    for k in q.RAW_KEYS:
        scale = max(float(np.abs(c[k]).max()), 1e-300)
        assert np.abs(c[k] - g[k]).max() <= 1e-12 * scale, k


def test_gpu_report_and_gate_match_cpu():
    pytest.importorskip("warp")
    m = _curved_with_bad_elements()
    ec, eg = q.element_measures(m, backend="cpu"), q.element_measures(m, backend="gpu")
    assert np.array_equal(ec["jacobian_state"], eg["jacobian_state"])
    assert (ec["jacobian_state"] != q.STATE_VALID).sum() >= 1 and ec["jacobian_state"][3] == q.STATE_INVERTED
    for k in ("jacobian_ratio_min", "jacobian_ratio_max", "scaled_jacobian", "scaled_jacobian_curved", "volume"):
        assert np.abs(ec[k] - eg[k]).max() <= 1e-12 * max(1.0, float(np.abs(ec[k]).max())), k
    qc, qg = q.mesh_quality(m, backend="cpu"), q.mesh_quality(m, backend="gpu")
    assert [w.id for w in qc.worst] == [w.id for w in qg.worst]
    assert [c.status for c in qc.checks] == [c.status for c in qg.checks]
    assert qc.n_invalid == qg.n_invalid and qc.volume == pytest.approx(qg.volume, rel=1e-13)


def test_gpu_handles_empty_and_straight_meshes():
    pytest.importorskip("warp")
    m = box_mesh((1.0, 1.0, 1.0), (3, 3, 3))
    rmin, rmax = q.jacobian_bounds(m, backend="gpu")
    assert np.abs(rmin - 1).max() < 1e-12 and np.abs(rmax - 1).max() < 1e-12
    empty = box_mesh()
    empty.tets = empty.tets[:0]
    assert q.raw_measures(empty, backend="gpu")["bmin"].shape == (0,)
