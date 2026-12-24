"""About 100k TET10 elements: the operator against its own GPU CSR, float32 against float64 (slow)."""

import numpy as np
import pytest

pytest.importorskip("warp")
cp = pytest.importorskip("cupy")

from fea.core.materials import get_material  # noqa: E402
from fea.core.testing import box_mesh  # noqa: E402
from fea.fem.matfree import StiffnessOperator  # noqa: E402

pytestmark = [pytest.mark.gpu, pytest.mark.slow]

FP64_RTOL = 1e-12
FP32_RTOL = 1e-6


def test_100k_elements_matches_csr(record_property):
    mesh = box_mesh((1.0, 1.0, 1.0), (26, 26, 26))  # 105,456 elements, 446,631 dofs
    mats = {1: get_material("steel")}
    x = np.random.default_rng(0).standard_normal(mesh.n_dof)
    op = StiffnessOperator(mesh, mats)
    with cp.cuda.Device(op._ordinal):
        xd = cp.asarray(x)
        y = op.matvec(xd)
        A = op.to_csr()
        ref = A @ xd
        err = float(cp.linalg.norm(y - ref) / cp.linalg.norm(ref))
        assert err < FP64_RTOL
        del A
        op32 = StiffnessOperator(mesh, mats, dtype="float32")
        y32 = op32.matvec(xd.astype(cp.float32)).astype(cp.float64)
        err32 = float(cp.linalg.norm(y32 - y) / cp.linalg.norm(y))
        assert err32 < FP32_RTOL
    record_property("rel_err_fp64_vs_csr", err)
    record_property("rel_err_fp32_vs_fp64", err32)
    op.close()
    op32.close()
