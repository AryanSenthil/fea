"""Matrix-free elastic stiffness operator against scikit-fem (ElementTetP2 elasticity, same quadrature)."""

import numpy as np
import pytest

pytest.importorskip("warp")
cp = pytest.importorskip("cupy")

from matfree_reference import constrain, curved_box, skfem_elastic, straight_box  # noqa: E402

from fea.core.errors import InputError, MeshError  # noqa: E402
from fea.core.materials import get_material  # noqa: E402
from fea.core.mesh import Mesh  # noqa: E402
from fea.fem.matfree import StiffnessOperator, color_elements  # noqa: E402
from fea.fem.shape import tet_rule  # noqa: E402

pytestmark = pytest.mark.gpu

#: Relative error of K x against the assembled matrix (the brief asks for < 1e-12 in float64, ~1e-6 in float32).
FP64_RTOL = 1e-12
FP32_RTOL = 1e-6
#: Rigid-body residual ||K r|| / (max|K_ii| ||r||).
RIGID_TOL = {"float64": 1e-13, "float32": 1e-6}
#: Symmetry defect |x.Ky - y.Kx| / (||x|| ||Ky||).
SYM_TOL = {"float64": 1e-14, "float32": 1e-6}

MATERIALS = {1: get_material("steel"), 2: get_material("aluminum_6061_t6")}
RTOL = {"float64": FP64_RTOL, "float32": FP32_RTOL}


@pytest.fixture(scope="module", params=["straight", "curved"])
def case(request):
    mesh = straight_box() if request.param == "straight" else curved_box()
    pts, w = tet_rule(4)
    return request.param, mesh, skfem_elastic(mesh, MATERIALS, pts, w)


def _x(n, dtype, seed=0):
    """A random vector exactly representable in ``dtype`` (so input rounding is not counted)."""
    return np.random.default_rng(seed).standard_normal(n).astype(dtype).astype(np.float64)


@pytest.mark.parametrize("scatter", ["gather", "color", "atomic"])
@pytest.mark.parametrize("variant", ["geometric", "dense"])
@pytest.mark.parametrize("dtype", ["float64", "float32"])
def test_matvec_matches_assembled(case, dtype, variant, scatter):
    _, mesh, K = case
    op = StiffnessOperator(mesh, MATERIALS, dtype=dtype, variant=variant, scatter=scatter)
    x = _x(mesh.n_dof, dtype)
    y = op.matvec(x.astype(dtype))
    assert y.dtype == np.dtype(dtype) and y.shape == (mesh.n_dof,)
    ref = K @ x
    assert np.linalg.norm(y - ref) / np.linalg.norm(ref) < RTOL[dtype]


@pytest.mark.parametrize("rule_points", [14, 24])
def test_higher_rules_on_curved_mesh(rule_points):
    mesh = curved_box(divisions=(2, 2, 2))
    pts, w = tet_rule(rule_points)
    K = skfem_elastic(mesh, MATERIALS, pts, w)
    op = StiffnessOperator(mesh, MATERIALS, rule_points=rule_points)
    x = _x(mesh.n_dof, "float64")
    assert np.linalg.norm(op.matvec(x) - K @ x) / np.linalg.norm(K @ x) < FP64_RTOL


@pytest.mark.parametrize("variant", ["geometric", "dense"])
def test_diagonals_match_assembled(case, variant):
    _, mesh, K = case
    op = StiffnessOperator(mesh, MATERIALS, variant=variant)
    d = op.diagonal("numpy")
    scale = np.abs(K.diagonal()).max()
    assert np.abs(d - K.diagonal()).max() < FP64_RTOL * scale
    blocks = op.block_diagonal("numpy")
    idx = 3 * np.arange(mesh.n_nodes)[:, None] + np.arange(3)[None, :]
    ref = K.toarray()[idx[:, :, None], idx[:, None, :]]  # small test meshes: dense is fine
    assert blocks.shape == (mesh.n_nodes, 3, 3)
    assert np.abs(blocks - ref).max() < FP64_RTOL * scale


def _rigid_modes(nodes):
    c = nodes - nodes.mean(axis=0)
    modes = []
    for k in range(3):
        t = np.zeros_like(nodes)
        t[:, k] = 1.0
        modes.append(t.ravel())
    for axis in np.eye(3):
        modes.append(np.cross(axis, c).ravel())
    return modes


@pytest.mark.parametrize("dtype", ["float64", "float32"])
@pytest.mark.parametrize("variant", ["geometric", "dense"])
def test_rigid_body_modes_map_to_zero(case, dtype, variant):
    _, mesh, K = case
    op = StiffnessOperator(mesh, MATERIALS, dtype=dtype, variant=variant)
    scale = np.abs(K.diagonal()).max()
    for r in _rigid_modes(mesh.nodes):
        r = r.astype(dtype)
        assert np.linalg.norm(op.matvec(r)) / (scale * np.linalg.norm(r)) < RIGID_TOL[dtype]


@pytest.mark.parametrize("dtype", ["float64", "float32"])
@pytest.mark.parametrize("variant", ["geometric", "dense"])
def test_symmetric(case, dtype, variant):
    _, mesh, _ = case
    op = StiffnessOperator(mesh, MATERIALS, dtype=dtype, variant=variant)
    x = _x(mesh.n_dof, dtype, 1).astype(dtype)
    y = _x(mesh.n_dof, dtype, 2).astype(dtype)
    kx, ky = op.matvec(x).astype(np.float64), op.matvec(y).astype(np.float64)
    defect = abs(x.astype(np.float64) @ ky - y.astype(np.float64) @ kx)
    assert defect / (np.linalg.norm(x) * np.linalg.norm(ky)) < SYM_TOL[dtype]


@pytest.mark.parametrize("scatter", ["gather", "color", "atomic"])
def test_fixed_dofs_act_as_constrained_matrix(case, scatter):
    _, mesh, K = case
    fixed = np.concatenate([3 * mesh.face_nodes(1)[:, None] + np.arange(3), [[7, 11, 3 * mesh.n_nodes - 1]]], axis=None)
    Kc = constrain(K, np.unique(fixed))
    op = StiffnessOperator(mesh, MATERIALS, scatter=scatter)
    op.set_fixed_dofs(fixed)
    x = _x(mesh.n_dof, "float64")
    assert np.linalg.norm(op.matvec(x) - Kc @ x) / np.linalg.norm(Kc @ x) < FP64_RTOL
    assert np.abs(op.diagonal("numpy") - Kc.diagonal()).max() < FP64_RTOL * np.abs(K.diagonal()).max()
    b = op.block_diagonal("numpy")
    node, comp = np.unique(fixed) // 3, np.unique(fixed) % 3
    assert np.all(b[node, comp, comp] == 1.0)
    assert np.all(b[node, comp, (comp + 1) % 3] == 0.0) and np.all(b[node, (comp + 1) % 3, comp] == 0.0)
    mask = np.zeros(mesh.n_dof, dtype=bool)
    mask[fixed] = True
    op.set_fixed_dofs(mask)  # boolean mask form
    assert np.array_equal(op.fixed_dofs, np.unique(fixed))
    op.set_fixed_dofs([])
    assert np.linalg.norm(op.matvec(x) - K @ x) / np.linalg.norm(K @ x) < FP64_RTOL


@pytest.mark.parametrize("fixed", [False, True])
def test_to_csr_matches_assembled(case, fixed):
    _, mesh, K = case
    op = StiffnessOperator(mesh, MATERIALS)
    if fixed:
        dofs = 3 * mesh.face_nodes(2)
        op.set_fixed_dofs(dofs)
        K = constrain(K, dofs)
    A = op.to_csr()
    assert A.has_sorted_indices
    assert abs(A.get() - K).max() < FP64_RTOL * abs(K).max()
    x = _x(mesh.n_dof, "float64")
    assert np.linalg.norm((A @ cp.asarray(x)).get() - op.matvec(x)) < FP64_RTOL * np.linalg.norm(K @ x)


@pytest.mark.parametrize("scatter", ["gather", "color"])
def test_bit_reproducible(scatter):
    mesh = curved_box()
    x = _x(mesh.n_dof, "float64")
    a = StiffnessOperator(mesh, MATERIALS, scatter=scatter)
    b = StiffnessOperator(mesh, MATERIALS, scatter=scatter)
    y = a.matvec(x)
    assert np.array_equal(y, a.matvec(x))
    assert np.array_equal(y, b.matvec(x))
    assert np.array_equal(a.diagonal("numpy"), b.diagonal("numpy"))
    assert np.array_equal(a.to_csr().data.get(), b.to_csr().data.get())


def test_coloring_is_valid():
    mesh = curved_box()
    colors = color_elements(mesh.tets, mesh.n_nodes)
    assert colors.min() == 0
    for c in range(colors.max() + 1):
        nodes = mesh.tets[colors == c].ravel()
        assert len(nodes) == len(np.unique(nodes)), f"colour {c} has elements sharing a node"


def test_array_interop():
    mesh = straight_box(divisions=(2, 2, 1))
    op = StiffnessOperator(mesh, MATERIALS)
    x = _x(mesh.n_dof, "float64")
    y = op.matvec(x)
    # NumPy column vector and float32 input (cast to the operator's float64)
    assert np.array_equal(op.matvec(x[:, None])[:, 0], y)
    assert op.matvec(x.astype(np.float32)).dtype == np.float64
    # CuPy in, CuPy out, on the operator's device and a non-default stream
    with cp.cuda.Device(op._ordinal):
        xd = cp.asarray(x)
        with cp.cuda.Stream(non_blocking=True):
            yd = op.matvec(xd)
            assert isinstance(yd, cp.ndarray) and yd.device.id == op._ordinal
            assert np.array_equal(yd.get(), y)
        # Warp in, Warp out
        import warp as wp

        xw = wp.array(x, dtype=wp.float64, device=op.device)
        yw = op.matvec(xw)
        assert isinstance(yw, wp.array) and np.array_equal(yw.numpy(), y)
        assert np.array_equal((op @ xd).get(), y)


def test_linear_operators_and_block_jacobi():
    mesh = straight_box(divisions=(2, 2, 1))
    op = StiffnessOperator(mesh, MATERIALS)
    x = _x(mesh.n_dof, "float64")
    y = op.matvec(x)
    assert np.array_equal(op.as_linear_operator("scipy") @ x, y)
    with cp.cuda.Device(op._ordinal):
        assert np.array_equal((op.as_linear_operator("cupy") @ cp.asarray(x)).get(), y)
        blocks = op.block_diagonal("numpy")
        r = np.einsum("nij,nj->ni", blocks, x.reshape(-1, 3)).ravel()  # B x, so B^-1 (B x) = x
        assert np.allclose((op.block_jacobi("cupy") @ cp.asarray(r)).get(), x, rtol=1e-10, atol=0)
        assert np.allclose(op.block_jacobi("scipy") @ r, x, rtol=1e-10, atol=0)


def test_info_and_close():
    mesh = straight_box(divisions=(2, 2, 1))
    op = StiffnessOperator(mesh, MATERIALS, variant="dense", scatter="gather")
    info = op.info()
    assert info["n_dof"] == mesh.n_dof and info["variant"] == "dense"
    assert info["bytes_element_data_per_element"] >= 900 * 8
    op.close()
    assert op.memory_bytes() == {}


def test_errors():
    mesh = straight_box(divisions=(1, 1, 1))
    with pytest.raises(InputError, match="no material"):
        StiffnessOperator(mesh, {1: get_material("steel")})
    with pytest.raises(InputError):
        StiffnessOperator(mesh, MATERIALS, dtype="float16")
    with pytest.raises(InputError):
        StiffnessOperator(mesh, MATERIALS, variant="sparse")
    with pytest.raises(InputError):
        StiffnessOperator(mesh, MATERIALS, scatter="random")
    with pytest.raises(InputError):
        StiffnessOperator(mesh, MATERIALS, rule_points=1)
    op = StiffnessOperator(mesh, MATERIALS)
    with pytest.raises(InputError):
        op.set_fixed_dofs([mesh.n_dof])
    with pytest.raises(InputError):
        op.matvec(np.zeros(mesh.n_dof + 1))
    # an element whose curved edge folds it inside out
    bad = Mesh(nodes=mesh.nodes.copy(), tets=mesh.tets, tet_body=mesh.tet_body, tris=mesh.tris, tri_face=mesh.tri_face,
               tri_tet=mesh.tri_tet, tri_local=mesh.tri_local)
    t = mesh.tets[0]
    bad.nodes[t[4]] = bad.nodes[t[2]] + 2.0 * (bad.nodes[t[2]] - bad.nodes[t[0]])
    with pytest.raises(MeshError):
        StiffnessOperator(bad, MATERIALS)
