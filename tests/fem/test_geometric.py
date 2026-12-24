"""Geometric stiffness: symmetry, null space, and quadratic forms against closed-form integrals."""

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from fea.core.errors import InputError
from fea.core.mesh import TET_EDGES, Mesh
from fea.core.testing import box_mesh
from fea.fem.geometric import assemble_geometric_stiffness, element_geometric_stiffness, stress_tensor
from fea.fem.shape import TET10_NODES

QUAD_FORM_RTOL = 1e-12  # quadratic forms of fields the P2 space represents exactly
NULL_RTOL = 1e-13  # ||K_g t|| / (||K_g|| ||t||) for a rigid translation t

SIZE = (2.0, 0.3, 0.2)
DIVS = (6, 2, 2)


def _distorted_box(seed: int = 0) -> Mesh:
    """Box mesh with interior corner nodes moved and mid-edge nodes reset to edge midpoints (affine elements)."""
    m = box_mesh(SIZE, DIVS)
    rng = np.random.default_rng(seed)
    corners = np.unique(m.tets[:, :4])
    lo, hi = m.bbox()
    x = m.nodes[corners]
    inside = np.all((x > lo + 1e-9) & (x < hi - 1e-9), axis=1)
    h = np.array(SIZE) / np.array(DIVS)
    nodes = m.nodes.copy()
    nodes[corners[inside]] += rng.uniform(-0.15, 0.15, (inside.sum(), 3)) * h
    a = m.tets[:, 4:]
    mid = 0.5 * (nodes[m.tets[:, TET_EDGES[:, 0]]] + nodes[m.tets[:, TET_EDGES[:, 1]]])
    nodes[a] = mid
    out = Mesh(nodes=nodes, tets=m.tets, tet_body=m.tet_body, tris=m.tris, tri_face=m.tri_face,
               tri_tet=m.tri_tet, tri_local=m.tri_local)
    out.validate()
    assert inside.sum() >= 5
    return out


@pytest.fixture(params=["regular", "distorted"])
def bar(request) -> Mesh:
    return box_mesh(SIZE, DIVS) if request.param == "regular" else _distorted_box()


def _random_stress(mesh: Mesh, nq: int = 4, seed: int = 1) -> np.ndarray:
    return np.random.default_rng(seed).normal(0.0, 1e6, (mesh.n_tets, nq, 6))


def test_symmetric_bitwise_and_pattern_fixed(bar):
    kg = assemble_geometric_stiffness(bar, _random_stress(bar))
    zero = assemble_geometric_stiffness(bar, np.zeros(6))
    assert kg.shape == (bar.n_dof, bar.n_dof)
    assert kg.has_sorted_indices
    assert abs(kg - kg.T).max() == 0.0
    assert np.array_equal(kg.indptr, zero.indptr) and np.array_equal(kg.indices, zero.indices)


def test_zero_stress_gives_zero_matrix(bar):
    kg = assemble_geometric_stiffness(bar, np.zeros((bar.n_tets, 4, 6)))
    assert kg.nnz > 0 and not kg.data.any()


def test_rigid_translation_in_null_space(bar):
    kg = assemble_geometric_stiffness(bar, _random_stress(bar))
    norm = abs(kg).max() * np.sqrt(bar.n_dof)
    for comp in range(3):
        t = np.zeros(bar.n_dof)
        t[comp::3] = 1.0
        assert np.linalg.norm(kg @ t) / (norm * np.linalg.norm(t)) < NULL_RTOL


@pytest.mark.parametrize("comp", [0, 1, 2])
def test_uniaxial_quadratic_form_closed_form(bar, comp):
    """u_comp = w(x) = a x^2 + b x + c under uniform sigma_xx: u^T K_g u = sigma A integral (w')^2 dx."""
    s, (a, b, c) = -3.7e6, (0.8, -0.35, 0.02)
    kg = assemble_geometric_stiffness(bar, np.array([s, 0, 0, 0, 0, 0]))
    x = bar.nodes[:, 0]
    u = np.zeros(bar.n_dof)
    u[comp::3] = a * x**2 + b * x + c
    L, area = SIZE[0], SIZE[1] * SIZE[2]
    exact = s * area * (4 * a * a * L**3 / 3 + 2 * a * b * L**2 + b * b * L)
    assert u @ (kg @ u) == pytest.approx(exact, rel=QUAD_FORM_RTOL)


def _gauss_box_integral(f, size, n=4):
    """Tensor Gauss-Legendre integral of f(points (m, 3)) over [0, size]; exact for degree 2n-1 per axis."""
    g, w = np.polynomial.legendre.leggauss(n)
    axes = [0.5 * L * (g + 1) for L in size]
    wts = [0.5 * L * w for L in size]
    X, Y, Z = np.meshgrid(*axes, indexing="ij")
    W = np.einsum("i,j,k->ijk", *wts)
    return float((f(np.column_stack([X.ravel(), Y.ravel(), Z.ravel()])) * W.ravel()).sum())


def test_general_stress_and_quadratic_field(bar):
    """Constant full stress tensor, quadratic vector field: compare with sum_i grad(u_i) . sigma . grad(u_i)."""
    rng = np.random.default_rng(7)
    s6 = rng.normal(0.0, 1e6, 6)
    sig = np.array([[s6[0], s6[3], s6[5]], [s6[3], s6[1], s6[4]], [s6[5], s6[4], s6[2]]])  # xx yy zz xy yz zx
    lin = rng.normal(size=(3, 3))  # u_i = lin[i] . x + x . quad[i] . x
    quad = rng.normal(size=(3, 3, 3))
    quad = 0.5 * (quad + np.swapaxes(quad, 1, 2))

    def field(p):
        return p @ lin.T + np.einsum("mj,ijk,mk->mi", p, quad, p)

    def integrand(p):
        grads = lin[None] + 2.0 * np.einsum("ijk,mk->mij", quad, p)  # (m, i, j) = du_i/dx_j
        return np.einsum("mij,jk,mik->m", grads, sig, grads)

    kg = assemble_geometric_stiffness(bar, s6)
    u = field(bar.nodes).ravel()
    assert u @ (kg @ u) == pytest.approx(_gauss_box_integral(integrand, SIZE), rel=QUAD_FORM_RTOL)


def test_element_stress_varies_per_element(bar):
    """Piecewise-constant sigma_xx with u_y = b x: the form is sum_e sigma_e b^2 V_e."""
    rng = np.random.default_rng(3)
    s_e = rng.normal(0.0, 1e6, bar.n_tets)
    stress = np.zeros((bar.n_tets, 1, 6))
    stress[:, 0, 0] = s_e
    kg = assemble_geometric_stiffness(bar, stress)
    b = 0.37
    u = np.zeros(bar.n_dof)
    u[1::3] = b * bar.nodes[:, 0]
    exact = float((s_e * b * b * bar.corner_volumes()).sum())
    assert u @ (kg @ u) == pytest.approx(exact, rel=QUAD_FORM_RTOL)


def test_element_matrices_scatter_to_global():
    m = box_mesh((1.0, 0.5, 0.4), (2, 1, 1))
    stress = _random_stress(m)
    dense = np.zeros((m.n_dof, m.n_dof))
    for e, tet in enumerate(m.tets):
        dofs = (3 * tet[:, None] + np.arange(3)).ravel()
        dense[np.ix_(dofs, dofs)] += element_geometric_stiffness(m.nodes[tet], stress[e])
    kg = assemble_geometric_stiffness(m, stress).toarray()
    assert np.abs(kg - dense).max() <= 1e-14 * np.abs(dense).max()


def test_element_objectivity_under_rotation():
    """Rotating the element, the stress and the displacement together leaves u^T K_g u unchanged."""
    rng = np.random.default_rng(11)
    xe = TET10_NODES * np.array([1.3, 0.7, 0.9]) + rng.normal(0, 0.02, (10, 3))
    xe[4:] = 0.5 * (xe[TET_EDGES[:, 0]] + xe[TET_EDGES[:, 1]])
    s6 = rng.normal(0, 1e6, (4, 6))
    u = rng.normal(size=(10, 3))
    q = Rotation.from_euler("xyz", [0.3, -1.1, 2.0]).as_matrix()
    sig = stress_tensor(s6)
    sig_r = q @ sig @ q.T
    s6_r = sig_r[:, [0, 1, 2, 0, 1, 2], [0, 1, 2, 1, 2, 0]]
    k0 = element_geometric_stiffness(xe, s6)
    k1 = element_geometric_stiffness(xe @ q.T, s6_r)
    e0 = u.ravel() @ k0 @ u.ravel()
    e1 = (u @ q.T).ravel() @ k1 @ (u @ q.T).ravel()
    assert e1 == pytest.approx(e0, rel=1e-12)
    assert np.abs(k0 - k0.T).max() == 0.0


def test_stress_broadcasting_matches_full_array():
    m = box_mesh((1.0, 0.5, 0.4), (2, 2, 1))
    s6 = np.array([1.0, -2.0, 0.5, 0.3, -0.1, 0.2]) * 1e6
    full = assemble_geometric_stiffness(m, np.broadcast_to(s6, (m.n_tets, 4, 6)).copy())
    for shape in [(6,), (1, 1, 6), (m.n_tets, 1, 6)]:
        other = assemble_geometric_stiffness(m, np.broadcast_to(s6, shape).copy())
        assert abs(other - full).max() == 0.0


def test_higher_rule_agrees_for_constant_stress():
    m = _distorted_box()
    s6 = np.array([1.0, -2.0, 0.5, 0.3, -0.1, 0.2]) * 1e6
    k4 = assemble_geometric_stiffness(m, s6, rule_points=4)
    k14 = assemble_geometric_stiffness(m, s6, rule_points=14)
    assert abs(k14 - k4).max() <= 1e-12 * abs(k4).max()


@pytest.mark.parametrize("bad", [np.zeros(5), np.zeros((1, 3, 6)), np.zeros((7, 4, 6)), np.full(6, np.nan)])
def test_bad_stress_raises(bad):
    m = box_mesh((1.0, 1.0, 1.0), (1, 1, 1))
    with pytest.raises(InputError):
        assemble_geometric_stiffness(m, bad)


def test_rerun_is_bitwise_identical():
    m = _distorted_box()
    s = _random_stress(m)
    a, b = assemble_geometric_stiffness(m, s), assemble_geometric_stiffness(m, s)
    assert np.array_equal(a.data, b.data) and np.array_equal(a.indices, b.indices)


@pytest.mark.gpu
def test_matches_gpu_assembly():
    """The Warp/GPU geometric stiffness (another builder's) must agree with this CPU one."""
    gpu = pytest.importorskip("fea.fem.gpu.assembly")
    from fea.core.config import settings

    m = _distorted_box()
    s = _random_stress(m)
    cpu = assemble_geometric_stiffness(m, s)
    other = gpu.assemble_geometric_stiffness(m, s, device=settings().gpu_device)
    assert np.array_equal(cpu.indptr, other.indptr) and np.array_equal(cpu.indices, other.indices)
    assert abs(cpu - other).max() <= 1e-13 * abs(cpu).max()
