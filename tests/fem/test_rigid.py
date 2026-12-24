"""Rigid-body modes, null-space counts and mass properties."""

import numpy as np
import pytest
import scipy.linalg as la
import scipy.sparse as sp
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

from fea.core.errors import InputError, NotSupportedError
from fea.core.materials import Material
from fea.core.mesh import Mesh
from fea.core.testing import box_mesh
from fea.fem.rigid import (
    constrained_rigid_modes,
    count_rigid_modes,
    rigid_body_modes,
    total_mass_and_inertia,
)

E, NU, RHO = 210e9, 0.3, 7850.0
NULL_RTOL = 1e-12  # ||K R|| / (||K|| ||R||)
ORTHO_ATOL = 1e-12  # |R^T M R - I|
INERTIA_RTOL = 1e-12  # mass properties of boxes against closed form
DENSE_NULL_TOL = 1e-10  # eigenvalue of the Jacobi-scaled K counted as zero in the dense cross-check


def skfem_matrices(mesh, young=E, nu=NU, rho=RHO):
    """(K, M) of a straight-sided TET10 mesh from scikit-fem's P2 vector element, in dof 3 * node + component."""
    from skfem import Basis, BilinearForm, ElementTetP2, ElementVector, MeshTet, asm
    from skfem.helpers import dot
    from skfem.models.elasticity import lame_parameters, linear_elasticity

    @BilinearForm
    def mass(u, v, w):
        return rho * dot(u, v)

    corners = np.unique(mesh.tets[:, :4])
    remap = np.full(mesh.n_nodes, -1, dtype=np.int64)
    remap[corners] = np.arange(len(corners))
    m = MeshTet(mesh.nodes[corners].T.copy(), remap[mesh.tets[:, :4]].T.copy())
    basis = Basis(m, ElementVector(ElementTetP2()), intorder=4)
    tree = cKDTree(mesh.nodes)
    perm = np.empty(basis.N, dtype=np.int64)
    for comp, idx in enumerate(basis.split_indices()):
        dist, node = tree.query(basis.doflocs[:, idx].T)
        assert dist.max() < 1e-9
        perm[3 * node + comp] = idx
    K = asm(linear_elasticity(*lame_parameters(young, nu)), basis).tocsr()[perm][:, perm]
    M = asm(mass, basis).tocsr()[perm][:, perm]
    return K.tocsr(), M.tocsr()


def assembled_stiffness(mesh, module="fea.fem.assembly"):
    """Stiffness from the engine's own CPU or GPU assembly (other builders' modules)."""
    assembly = pytest.importorskip(module)
    mat = Material(name="t", youngs_modulus=E, poisson_ratio=NU, density=RHO)
    if module.endswith("gpu.assembly"):
        from fea.core.config import settings

        return sp.csr_matrix(assembly.assemble_stiffness(mesh, {1: mat}, device=settings().gpu_device))
    return sp.csr_matrix(assembly.assemble_stiffness(mesh, {1: mat}))


def merge(a: Mesh, b: Mesh) -> Mesh:
    """Two meshes side by side in one, unconnected; body ids kept."""
    off = a.n_nodes
    return Mesh(
        nodes=np.vstack([a.nodes, b.nodes]), tets=np.vstack([a.tets, b.tets + off]),
        tet_body=np.concatenate([a.tet_body, b.tet_body]), tris=np.vstack([a.tris, b.tris + off]),
        tri_face=np.concatenate([a.tri_face, b.tri_face]),
        tri_tet=np.concatenate([a.tri_tet, b.tri_tet + a.n_tets]), tri_local=np.concatenate([a.tri_local, b.tri_local]),
    )


def dofs(nodes, comps=(0, 1, 2)) -> np.ndarray:
    return (3 * np.asarray(nodes)[:, None] + np.asarray(comps)).ravel()


def dense_nullity(K) -> int:
    """Independent count: eigenvalues of the Jacobi-scaled dense matrix below DENSE_NULL_TOL."""
    k = K.toarray()
    d = np.diag(k)
    live = d > 0
    s = 1 / np.sqrt(d[live])
    ev = la.eigvalsh(k[np.ix_(live, live)] * s[:, None] * s[None, :])
    return int((ev < DENSE_NULL_TOL).sum() + (~live).sum())


@pytest.fixture(scope="module")
def box():
    return box_mesh((1.0, 0.5, 0.3), (3, 2, 2), origin=(0.2, -0.4, 1.0))


@pytest.fixture(scope="module")
def box_km(box):
    return skfem_matrices(box)


# ------------------------------------------------------------------------------------------ modes
@pytest.mark.parametrize("source", ["skfem", "fea.fem.assembly", pytest.param("fea.fem.gpu.assembly", marks=pytest.mark.gpu)])
def test_rigid_modes_in_null_space_of_K(box, box_km, source):
    K = box_km[0] if source == "skfem" else assembled_stiffness(box, source)
    for R in (rigid_body_modes(box), rigid_body_modes(box, orthonormal=False)):
        rel = np.abs(K @ R).max() / (abs(K).max() * np.abs(R).max())
        assert rel < NULL_RTOL


def test_orthonormal_and_same_span(box):
    raw = rigid_body_modes(box, orthonormal=False)
    R = rigid_body_modes(box)
    assert np.abs(R.T @ R - np.eye(6)).max() < ORTHO_ATOL
    coef = np.linalg.lstsq(R, raw, rcond=None)[0]
    assert np.abs(R @ coef - raw).max() < 1e-12 * np.abs(raw).max()
    # Gram-Schmidt keeps column order: column 0 is still the x translation
    assert np.allclose(R[:, 0], raw[:, 0] / np.linalg.norm(raw[:, 0]), rtol=0, atol=1e-15)


@pytest.mark.parametrize("lumped", [False, True])
def test_mass_orthonormal(box, box_km, lumped):
    M = box_km[1]
    mass = np.asarray(M.sum(axis=1)).ravel() if lumped else M
    R = rigid_body_modes(box, mass=mass)
    MR = mass[:, None] * R if lumped else M @ R
    assert np.abs(R.T @ MR - np.eye(6)).max() < ORTHO_ATOL


def test_raw_rotations_about_centre_of_mass(box, box_km):
    R = rigid_body_modes(box, orthonormal=False, mass=box_km[1])
    centre = np.array([0.2 + 0.5, -0.4 + 0.25, 1.0 + 0.15])
    d = box.nodes - centre
    expected_about_x = np.column_stack([np.zeros(len(d)), -d[:, 2], d[:, 1]]).ravel()
    assert np.abs(R[:, 3] - expected_about_x).max() < 1e-12
    # translation part of a rotation about the centre carries no momentum: t^T M r = 0
    assert np.abs(R[:, :3].T @ (box_km[1] @ R[:, 3:])).max() < 1e-10 * box_km[1].sum()


def test_rigid_modes_as_amg_near_null_space():
    """pyamg smoothed aggregation on a clamped bar: rigid-mode B needs far fewer CG iterations than constants."""
    pyamg = pytest.importorskip("pyamg")
    m = box_mesh((1.0, 0.2, 0.2), (20, 3, 3))
    K = skfem_matrices(m)[0]
    free = np.setdiff1d(np.arange(m.n_dof), dofs(m.face_nodes(1)))
    A = K[free][:, free].tocsr()
    f = np.zeros(m.n_dof)
    f[3 * m.face_nodes(2) + 2] = -1.0
    iterations = {}
    for name, B in [("constants", None), ("rigid", rigid_body_modes(m)[free])]:
        ml = pyamg.smoothed_aggregation_solver(A, B=B, symmetry="hermitian", max_coarse=500)
        res = []
        x = ml.solve(f[free], tol=1e-8, accel="cg", residuals=res, maxiter=1000)
        assert np.linalg.norm(f[free] - A @ x) < 1e-7 * np.linalg.norm(f[free])
        iterations[name] = len(res) - 1
    assert iterations["rigid"] < 0.5 * iterations["constants"]  # measured 28 vs 142


def test_mass_shape_checked(box):
    with pytest.raises(InputError):
        rigid_body_modes(box, mass=np.ones(5))


# ----------------------------------------------------------------------------------------- counts
def _cases(mesh):
    x = mesh.nodes
    lo, _ = mesh.bbox()
    face = mesh.face_nodes(1)
    corner = int(np.argmin(np.linalg.norm(x - lo, axis=1)))
    edge = np.flatnonzero((np.abs(x[:, 0] - lo[0]) < 1e-12) & (np.abs(x[:, 1] - lo[1]) < 1e-12))  # a line along z
    c_a = corner
    c_b = int(np.argmin(np.linalg.norm(x - (lo + [1.0, 0, 0]), axis=1)))
    c_c = int(np.argmin(np.linalg.norm(x - (lo + [0, 0.5, 0]), axis=1)))
    return {
        "free": (np.array([], dtype=np.int64), 6),
        "clamped face": (dofs(face), 0),
        "one node pinned": (dofs([corner]), 3),
        "line pinned": (dofs(edge), 1),
        "3-2-1": (np.concatenate([dofs([c_a]), dofs([c_b], (1, 2)), dofs([c_c], (2,))]), 0),
        "x fixed on a face": (dofs(face, (0,)), 3),
    }


CASES = ["free", "clamped face", "one node pinned", "line pinned", "3-2-1", "x fixed on a face"]


@pytest.mark.parametrize("case", CASES)
@pytest.mark.parametrize("how", ["removed", "identity", "penalty"])
def test_count_rigid_modes(box, box_km, case, how):
    K = box_km[0]
    fixed, expected = _cases(box)[case]
    if how == "removed":
        free = np.setdiff1d(np.arange(box.n_dof), fixed)
        Kc = K[free][:, free]
    else:
        keep = np.ones(box.n_dof)
        keep[fixed] = 0.0
        diag = np.zeros(box.n_dof)
        diag[fixed] = 1.0 if how == "identity" else 1e8 * K.diagonal().max()
        Kc = (sp.diags(keep) @ K @ sp.diags(keep) + sp.diags(diag)).tocsr()
    assert count_rigid_modes(Kc) == expected
    assert dense_nullity(Kc) == expected
    assert constrained_rigid_modes(box, fixed) == expected


def test_count_two_unconnected_bodies_and_orphan_node():
    a = box_mesh((1.0, 0.4, 0.4), (3, 1, 1))
    b = box_mesh((0.5, 0.5, 0.5), (1, 1, 1), origin=(2.0, 0.0, 0.0), body=2)
    m = merge(a, b)
    K = skfem_matrices(m)[0]
    assert count_rigid_modes(K) == 12 == constrained_rigid_modes(m, [])
    fixed = dofs(a.face_nodes(1))
    free = np.setdiff1d(np.arange(m.n_dof), fixed)
    assert count_rigid_modes(K[free][:, free]) == 6 == constrained_rigid_modes(m, fixed)
    # a node that belongs to no element adds its free dofs
    orphan = Mesh(nodes=np.vstack([a.nodes, [[9.0, 9.0, 9.0]]]), tets=a.tets, tet_body=a.tet_body, tris=a.tris,
                  tri_face=a.tri_face, tri_tet=a.tri_tet, tri_local=a.tri_local)
    K_orphan = sp.block_diag([skfem_matrices(a)[0], sp.csr_matrix((3, 3))]).tocsr()
    assert count_rigid_modes(K_orphan) == 9 == constrained_rigid_modes(orphan, [])
    assert constrained_rigid_modes(orphan, [3 * a.n_nodes]) == 8


def test_count_larger_mesh_uses_iteration():
    m = box_mesh((1.0, 0.1, 0.1), (20, 2, 2))
    K = skfem_matrices(m)[0]
    assert K.shape[0] > 1000
    assert count_rigid_modes(K) == 6
    pinned = np.setdiff1d(np.arange(m.n_dof), dofs([0]))
    assert count_rigid_modes(K[pinned][:, pinned]) == 3


def test_count_thin_wire():
    """A 1000:1 wire one element thick: its softest bending modes measure 2.6e-12, still not rigid."""
    m = box_mesh((1.0, 0.001, 0.001), (200, 1, 1))
    assert count_rigid_modes(skfem_matrices(m)[0]) == 6


class _LuSolver:
    """Minimal ``fea.solvers.base.LinearSolver`` for the solver= seam."""

    name = "test-lu"

    def factorize(self, A, *, symmetric=True, positive_definite=True):
        from scipy.sparse.linalg import splu

        lu = splu(sp.csc_matrix(A))

        class _F:
            n, exact, stats = A.shape[0], True, {}
            freed = False

            def solve(self, b):
                return lu.solve(b)

            def free(self):
                _F.freed = True

        self.last = _F
        return _F()


def test_count_with_external_solver():
    m = box_mesh((1.0, 0.1, 0.1), (20, 2, 2))
    K = skfem_matrices(m)[0]
    solver = _LuSolver()
    assert count_rigid_modes(K, solver=solver, max_dof=10) == 6
    assert solver.last.freed
    cpu = pytest.importorskip("fea.solvers.cpu")
    assert count_rigid_modes(K, solver=cpu.SuperLUSolver()) == 6


def test_count_rejects_bad_input():
    with pytest.raises(InputError):
        count_rigid_modes(sp.diags([1.0, -1.0, 1.0]))
    with pytest.raises(NotSupportedError):
        count_rigid_modes(sp.identity(50), max_dof=10)
    with pytest.raises(InputError):
        constrained_rigid_modes(box_mesh(), [10**6])


# --------------------------------------------------------------------------------- mass properties
def _box_inertia(m, a, b, c):
    return m / 12 * np.diag([b * b + c * c, a * a + c * c, a * a + b * b])


def test_box_mass_and_inertia_closed_form():
    size, origin = (1.2, 0.5, 0.3), (0.3, -2.0, 5.0)
    mesh = box_mesh(size, (3, 2, 2), origin=origin)
    steel = Material(name="s", youngs_modulus=E, poisson_ratio=NU, density=RHO)
    m, c, inertia = total_mass_and_inertia(mesh, {1: steel})
    m_exact = RHO * np.prod(size)
    assert m == pytest.approx(m_exact, rel=INERTIA_RTOL)
    assert np.abs(c - (np.array(origin) + 0.5 * np.array(size))).max() < INERTIA_RTOL * 5.0
    exact = _box_inertia(m_exact, *size)
    assert np.abs(inertia - exact).max() < INERTIA_RTOL * np.abs(exact).max()


def test_rotated_box_inertia():
    size = (1.2, 0.5, 0.3)
    mesh = box_mesh(size, (3, 2, 2))
    q = Rotation.from_euler("zyx", [0.4, -0.7, 1.9]).as_matrix()
    shift = np.array([3.0, -1.0, 2.0])
    mesh.nodes = mesh.nodes @ q.T + shift
    mat = Material(name="al", youngs_modulus=70e9, poisson_ratio=0.33, density=2700.0)
    m, c, inertia = total_mass_and_inertia(mesh, {1: mat})
    exact = q @ _box_inertia(2700.0 * np.prod(size), *size) @ q.T
    assert np.abs(c - (q @ (0.5 * np.array(size)) + shift)).max() < 1e-12 * 4.0
    assert np.abs(inertia - exact).max() < INERTIA_RTOL * np.abs(exact).max()


def test_two_bodies_parallel_axis():
    a = box_mesh((1.0, 0.4, 0.2), (2, 1, 1))
    b = box_mesh((0.5, 0.4, 0.2), (1, 1, 1), origin=(1.0, 0.0, 0.0), body=2)
    mats = {1: Material(name="a", youngs_modulus=E, poisson_ratio=NU, density=7000.0),
            2: Material(name="b", youngs_modulus=E, poisson_ratio=NU, density=2000.0)}
    m, c, inertia = total_mass_and_inertia(merge(a, b), mats)
    parts = [(7000.0 * 0.08, np.array([0.5, 0.2, 0.1]), (1.0, 0.4, 0.2)),
             (2000.0 * 0.04, np.array([1.25, 0.2, 0.1]), (0.5, 0.4, 0.2))]
    m_exact = sum(p[0] for p in parts)
    c_exact = sum(p[0] * p[1] for p in parts) / m_exact
    exact = np.zeros((3, 3))
    for mi, ci, size in parts:
        d = ci - c_exact
        exact += _box_inertia(mi, *size) + mi * (d @ d * np.eye(3) - np.outer(d, d))
    assert m == pytest.approx(m_exact, rel=INERTIA_RTOL)
    assert np.abs(c - c_exact).max() < 1e-12
    assert np.abs(inertia - exact).max() < INERTIA_RTOL * np.abs(exact).max()


def test_missing_material_raises():
    with pytest.raises(InputError):
        total_mass_and_inertia(box_mesh(body=3), {1: Material(name="x", youngs_modulus=1e9, poisson_ratio=0.3, density=1.0)})
