"""Matrix-free heat-conduction operator against scikit-fem (ElementTetP2, k grad u . grad v, same quadrature)."""

import numpy as np
import pytest

pytest.importorskip("warp")
cp = pytest.importorskip("cupy")

from matfree_reference import constrain, curved_box, skfem_conduction, straight_box  # noqa: E402

from fea.core.errors import InputError  # noqa: E402
from fea.core.materials import Material, get_material  # noqa: E402
from fea.fem.matfree import ConductivityOperator  # noqa: E402
from fea.fem.shape import tet_rule  # noqa: E402

pytestmark = pytest.mark.gpu

FP64_RTOL = 1e-12
FP32_RTOL = 1e-6
#: ||K 1|| / (max|K_ii| sqrt(n)): constants are in the null space.
CONSTANT_TOL = {"float64": 1e-13, "float32": 1e-6}
SYM_TOL = {"float64": 1e-14, "float32": 1e-6}

MATERIALS = {1: get_material("copper"), 2: get_material("stainless_304")}
RTOL = {"float64": FP64_RTOL, "float32": FP32_RTOL}


@pytest.fixture(scope="module", params=["straight", "curved"])
def case(request):
    mesh = straight_box() if request.param == "straight" else curved_box()
    pts, w = tet_rule(4)
    return mesh, skfem_conduction(mesh, MATERIALS, pts, w)


def _x(n, dtype, seed=0):
    return np.random.default_rng(seed).standard_normal(n).astype(dtype).astype(np.float64)


@pytest.mark.parametrize("scatter", ["gather", "color", "atomic"])
@pytest.mark.parametrize("variant", ["geometric", "dense"])
@pytest.mark.parametrize("dtype", ["float64", "float32"])
def test_matvec_matches_assembled(case, dtype, variant, scatter):
    mesh, K = case
    op = ConductivityOperator(mesh, MATERIALS, dtype=dtype, variant=variant, scatter=scatter)
    assert op.shape == (mesh.n_nodes, mesh.n_nodes)
    x = _x(mesh.n_nodes, dtype)
    y = op.matvec(x.astype(dtype))
    assert np.linalg.norm(y - K @ x) / np.linalg.norm(K @ x) < RTOL[dtype]


@pytest.mark.parametrize("dtype", ["float64", "float32"])
def test_constants_symmetry_diagonal(case, dtype):
    mesh, K = case
    op = ConductivityOperator(mesh, MATERIALS, dtype=dtype)
    scale = np.abs(K.diagonal()).max()
    one = np.ones(mesh.n_nodes, dtype=dtype)
    assert np.linalg.norm(op.matvec(one)) / (scale * np.sqrt(mesh.n_nodes)) < CONSTANT_TOL[dtype]
    x, y = _x(mesh.n_nodes, dtype, 1).astype(dtype), _x(mesh.n_nodes, dtype, 2).astype(dtype)
    kx, ky = op.matvec(x).astype(float), op.matvec(y).astype(float)
    assert abs(x.astype(float) @ ky - y.astype(float) @ kx) / (np.linalg.norm(x) * np.linalg.norm(ky)) < SYM_TOL[dtype]
    assert np.abs(op.diagonal("numpy") - K.diagonal()).max() < RTOL[dtype] * scale
    b = op.block_diagonal("numpy")
    assert b.shape == (mesh.n_nodes, 1, 1)


def test_fixed_dofs_and_csr(case):
    mesh, K = case
    fixed = mesh.face_nodes([1, 6])
    Kc = constrain(K, fixed)
    op = ConductivityOperator(mesh, MATERIALS)
    op.set_fixed_dofs(fixed)
    x = _x(mesh.n_nodes, "float64")
    assert np.linalg.norm(op.matvec(x) - Kc @ x) / np.linalg.norm(Kc @ x) < FP64_RTOL
    assert np.abs(op.diagonal("numpy") - Kc.diagonal()).max() < FP64_RTOL * np.abs(K.diagonal()).max()
    A = op.to_csr()
    assert abs(A.get() - Kc).max() < FP64_RTOL * abs(K).max()
    with cp.cuda.Device(op._ordinal):
        r = cp.asarray(op.diagonal("numpy") * x)
        assert np.allclose((op.block_jacobi("cupy") @ r).get(), x, rtol=1e-12, atol=0)


def test_missing_conductivity():
    mesh = straight_box(divisions=(1, 1, 1), two_bodies=False)
    m = Material(name="no_k", youngs_modulus=1e9, poisson_ratio=0.3, density=1000.0)
    with pytest.raises(InputError, match="conductivity"):
        ConductivityOperator(mesh, {1: m})
