"""Euler column: linear buckling with K_g from a uniform axial stress, against pi^2 E I / L_eff^2.

The stiffness comes from scikit-fem (an independent library) and, when it exists, from ``fea.fem.assembly``.
The 3D answer sits slightly below Euler: shear (Timoshenko) and the sigma_xx (du_x/dx)^2 term of the
continuum geometric stiffness both soften it. For pinned-pinned that is about -0.83 percent here;
the 3D result lands within 0.1 percent of that corrected value. Measured (scikit-fem K, 2026-12-21):
fixed-free +0.37 % (20x2x2) and +0.16 % (40x2x2); pinned-pinned -0.77 % and -0.80 % against Euler.
"""

import numpy as np
import pytest
import scipy.sparse as sp
from scipy.sparse.linalg import LinearOperator, eigsh, splu
from scipy.spatial import cKDTree

from fea.core.materials import Material
from fea.core.testing import BOX_FACES, box_mesh
from fea.fem.elemgeom import tri_geometry
from fea.fem.geometric import assemble_geometric_stiffness
from fea.fem.shape import tri_rule_degree

E, NU, L, B = 210e9, 0.3, 1.0, 0.05
SIGMA_REF = -1e6  # Pa, uniform axial compression of the reference load
EULER_RTOL = 0.01  # the plan's target: first load factor within 1 percent of Euler
BEAM_RTOL = 0.002  # pinned-pinned against Euler corrected for shear and the continuum geometric term
PAIR_RTOL = 1e-3  # square section: the two bending planes buckle at the same load
DIVISIONS = [(20, 2, 2), (40, 2, 2)]


def skfem_stiffness(mesh, young, nu):
    """TET10 stiffness from scikit-fem's P2 vector element, reordered to dof 3 * node + component."""
    from skfem import Basis, ElementTetP2, ElementVector, MeshTet, asm
    from skfem.models.elasticity import lame_parameters, linear_elasticity

    corners = np.unique(mesh.tets[:, :4])
    remap = np.full(mesh.n_nodes, -1, dtype=np.int64)
    remap[corners] = np.arange(len(corners))
    m = MeshTet(mesh.nodes[corners].T.copy(), remap[mesh.tets[:, :4]].T.copy())
    basis = Basis(m, ElementVector(ElementTetP2()), intorder=2)
    K = asm(linear_elasticity(*lame_parameters(young, nu)), basis).tocsr()
    tree = cKDTree(mesh.nodes)
    perm = np.empty(basis.N, dtype=np.int64)
    for comp, idx in enumerate(basis.split_indices()):
        dist, node = tree.query(basis.doflocs[:, idx].T)
        assert dist.max() < 1e-9
        perm[3 * node + comp] = idx
    return K[perm][:, perm].tocsr()


def assembled_stiffness(mesh, young, nu):
    assembly = pytest.importorskip("fea.fem.assembly")
    mat = Material(name="column", youngs_modulus=young, poisson_ratio=nu, density=7850.0)
    return sp.csr_matrix(assembly.assemble_stiffness(mesh, {1: mat}))


def gpu_stiffness(mesh, young, nu):
    assembly = pytest.importorskip("fea.fem.gpu.assembly")
    from fea.core.config import settings

    mat = Material(name="column", youngs_modulus=young, poisson_ratio=nu, density=7850.0)
    return sp.csr_matrix(assembly.assemble_stiffness(mesh, {1: mat}, device=settings().gpu_device))


STIFFNESS = {"skfem": skfem_stiffness, "assembly": assembled_stiffness, "gpu": gpu_stiffness}


def euler_factors(case: str) -> tuple[float, float]:
    """(Euler load factor, factor corrected for shear and the continuum geometric term)."""
    l_eff = 2 * L if case == "fixed-free" else L
    inertia, area = B**4 / 12, B * B
    euler = np.pi**2 * E * inertia / l_eff**2 / (area * abs(SIGMA_REF))
    kappa = 10 * (1 + NU) / (12 + 11 * NU)  # Cowper, square section
    shear = kappa * E / (2 * (1 + NU)) / abs(SIGMA_REF)  # kappa G A / (A |sigma|)
    continuum = euler / (1 + inertia / area * (np.pi / l_eff) ** 2)
    return euler, 1.0 / (1.0 / continuum + 1.0 / shear)


def supports(mesh, case: str) -> np.ndarray:
    """Fixed dofs: fixed-free clamps the x = 0 face; pinned-pinned holds both end faces laterally
    and the axial motion of the centre node of the x = 0 face."""
    x = mesh.nodes
    x0 = np.flatnonzero(np.abs(x[:, 0]) < 1e-12)
    x1 = np.flatnonzero(np.abs(x[:, 0] - L) < 1e-12)
    if case == "fixed-free":
        fixed = (3 * x0[:, None] + np.arange(3)).ravel()
    else:  # pinned-pinned: both end faces held laterally, axial motion held at the centre of one end
        centre = x0[np.argmin(np.linalg.norm(x[x0, 1:] - B / 2, axis=1))]
        assert np.linalg.norm(x[centre, 1:] - B / 2) < 1e-12
        lateral = np.concatenate([x0, x1])
        fixed = np.concatenate([(3 * lateral[:, None] + np.array([1, 2])).ravel(), [3 * centre]])
    return fixed


def buckling_factors(mesh, K, case: str, stress=None, k: int = 3) -> np.ndarray:
    """Smallest load factors of (K + lambda K_g) phi = 0, supports applied by removing dofs."""
    free = np.setdiff1d(np.arange(mesh.n_dof), supports(mesh, case))
    stress = np.array([SIGMA_REF, 0, 0, 0, 0, 0]) if stress is None else stress
    kg = assemble_geometric_stiffness(mesh, stress)
    kf = K[free][:, free].tocsc()
    lu = splu(kf)
    minv = LinearOperator(kf.shape, matvec=lu.solve, dtype=np.float64)
    # K_g phi = mu K phi with mu = -1 / lambda; the most negative mu is the first buckling factor.
    mu = eigsh(kg[free][:, free].tocsc(), k=k, M=kf, Minv=minv, which="SA", v0=np.ones(len(free)))[0]
    return np.sort(-1.0 / mu)


@pytest.mark.parametrize("source", ["skfem", "assembly", pytest.param("gpu", marks=pytest.mark.gpu)])
@pytest.mark.parametrize("case", ["fixed-free", "pinned-pinned"])
@pytest.mark.parametrize("divisions", DIVISIONS)
def test_euler_column(source, case, divisions, record_property):
    mesh = box_mesh((L, B, B), divisions)
    lam = buckling_factors(mesh, STIFFNESS[source](mesh, E, NU), case)
    euler, beam = euler_factors(case)
    record_property("lambda", lam.tolist())
    record_property("error_vs_euler", float(lam[0] / euler - 1))
    record_property("error_vs_beam", float(lam[0] / beam - 1))
    assert abs(lam[0] / euler - 1) < EULER_RTOL
    if case == "pinned-pinned":  # a clamped root also stops warping, so fixed-free sits above the beam value
        assert abs(lam[0] / beam - 1) < BEAM_RTOL
    assert lam[1] / lam[0] - 1 < PAIR_RTOL


def test_buckling_rerun_identical():
    mesh = box_mesh((L, B, B), (20, 2, 2))
    K = skfem_stiffness(mesh, E, NU)
    assert np.array_equal(buckling_factors(mesh, K, "pinned-pinned"), buckling_factors(mesh, K, "pinned-pinned"))


def test_euler_column_from_recovered_stress():
    """Full chain: end traction -> static solve -> stress at integration points (fea.fem.recovery) -> K_g."""
    recovery = pytest.importorskip("fea.fem.recovery")
    mesh = box_mesh((L, B, B), (40, 2, 2))
    K = skfem_stiffness(mesh, E, NU)
    pts, w = tri_rule_degree(2)
    tris = mesh.tris[mesh.face_tris(BOX_FACES["x1"])]
    N, wdA, _, _ = tri_geometry(mesh.nodes, tris, pts, w)
    f = np.zeros(mesh.n_dof)
    np.add.at(f, 3 * tris, SIGMA_REF * np.einsum("qa,tq->ta", N, wdA))  # traction sigma . n = (SIGMA_REF, 0, 0)
    free = np.setdiff1d(np.arange(mesh.n_dof), supports(mesh, "fixed-free"))
    u = np.zeros(mesh.n_dof)
    u[free] = splu(K[free][:, free].tocsc()).solve(f[free])
    mat = Material(name="column", youngs_modulus=E, poisson_ratio=NU, density=7850.0)
    stress_ip = recovery.strain_stress_ip(mesh, {1: mat}, u)[1]
    assert np.median(stress_ip[..., 0]) == pytest.approx(SIGMA_REF, rel=1e-3)
    lam = buckling_factors(mesh, K, "fixed-free", stress=stress_ip)
    euler, _ = euler_factors("fixed-free")
    assert abs(lam[0] / euler - 1) < EULER_RTOL
