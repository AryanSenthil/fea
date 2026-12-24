"""The linear limit: small loads reproduce the linear solution built on scikit-fem's stiffness."""

import numpy as np
import pytest
import scipy.sparse.linalg as spla
from nonlinear_helpers import face_dofs, traction_vector

from fea.core.materials import Material
from fea.core.testing import box_mesh
from fea.nonlinear import MODELS, solve_nonlinear, tangent_and_force

#: Displacement of the nonlinear solver against the scikit-fem linear solution, relative.
LINEAR_LIMIT_TOL = 1.0e-8
#: Tangent at zero displacement against scikit-fem's stiffness, relative to the largest entry.
STIFFNESS_TOL = 1.0e-10

E, NU = 200e9, 0.3
STEEL = Material(name="steel", youngs_modulus=E, poisson_ratio=NU, density=7800.0, yield_strength=250e6)


def _skfem_stiffness(mesh):
    """Linear elastic stiffness from scikit-fem (P2 tetrahedra), reordered to this mesh's degrees of freedom."""
    skfem = pytest.importorskip("skfem")
    from skfem.models.elasticity import lame_parameters, linear_elasticity

    corners = np.unique(mesh.tets[:, :4])
    renumber = np.full(mesh.n_nodes, -1)
    renumber[corners] = np.arange(corners.size)
    m = skfem.MeshTet(np.ascontiguousarray(mesh.nodes[corners].T), np.ascontiguousarray(renumber[mesh.tets[:, :4]].T))
    basis = skfem.Basis(m, skfem.ElementVector(skfem.ElementTetP2()), intorder=4)
    k = linear_elasticity(*lame_parameters(E, NU)).assemble(basis).tocsr()
    # match scikit-fem's dofs to (node, component) by location: each location carries one dof per component
    locs = basis.doflocs  # (3, n_dof)
    keys = {tuple(np.round(x, 9)): i for i, x in enumerate(mesh.nodes)}
    node_of = np.array([keys[tuple(np.round(locs[:, d], 9))] for d in range(locs.shape[1])])
    comp_of = np.empty(locs.shape[1], dtype=np.int64)
    for comp in range(3):
        comp_of[basis.nodal_dofs[comp]] = comp
        comp_of[basis.edge_dofs[comp]] = comp
    perm = np.empty(mesh.n_dof, dtype=np.int64)
    perm[3 * node_of + comp_of] = np.arange(mesh.n_dof)
    return k[perm][:, perm]


@pytest.fixture(scope="module")
def problem():
    mesh = box_mesh((0.3, 0.1, 0.1), (3, 2, 2))
    k = _skfem_stiffness(mesh)
    fixed = np.concatenate([face_dofs(mesh, 1, c) for c in range(3)])
    free = np.setdiff1d(np.arange(mesh.n_dof), fixed)
    return mesh, k, fixed, free


def test_tangent_at_zero_equals_the_scikit_fem_stiffness(problem):
    mesh, k_ref, _, _ = problem
    k = tangent_and_force(mesh, {1: STEEL}, np.zeros(mesh.n_dof), model="linear_elastic")[0]
    assert abs(k - k_ref).max() < STIFFNESS_TOL * abs(k_ref).max()


@pytest.mark.parametrize("model", MODELS)
def test_small_load_reproduces_the_linear_solution(problem, model):
    """A bending and shear load that strains the bar by about 1e-10: every model must give the linear answer."""
    mesh, k_ref, fixed, free = problem
    f = traction_vector(mesh, 2, (3.0, -2.0, 5.0))  # Pa
    u_ref = np.zeros(mesh.n_dof)
    u_ref[free] = spla.spsolve(k_ref[free][:, free].tocsc(), f[free])
    res = solve_nonlinear(mesh, {1: STEEL}, f_ext=f, fixed_dofs=fixed, model=model)
    err = np.abs(res.state.u - u_ref).max() / np.abs(u_ref).max()
    print(f"{model}: max relative difference to the scikit-fem linear solution = {err:.1e}")
    assert err < LINEAR_LIMIT_TOL
    assert res.state.peeq.max() == 0.0
    assert all(r.iterations <= 2 for r in res.reports)
    # reactions balance the load
    reaction = res.steps[-1].node_fields["reaction_force"].sum(axis=0)
    assert np.abs(reaction + f.reshape(-1, 3).sum(axis=0)).max() < 1e-9 * np.abs(f).sum()


def test_prescribed_displacement_reproduces_the_linear_solution(problem):
    mesh, k_ref, fixed, free = problem
    moved = face_dofs(mesh, 2, 2)
    fixed_all = np.concatenate([fixed, moved])
    values = np.concatenate([np.zeros(fixed.size), np.full(moved.size, 1e-11)])
    free_all = np.setdiff1d(np.arange(mesh.n_dof), fixed_all)
    u_ref = np.zeros(mesh.n_dof)
    u_ref[moved] = 1e-11
    u_ref[free_all] = spla.spsolve(k_ref[free_all][:, free_all].tocsc(), -(k_ref @ u_ref)[free_all])
    res = solve_nonlinear(mesh, {1: STEEL}, f_ext=np.zeros(mesh.n_dof), fixed_dofs=fixed_all, fixed_values=values, model="j2_log")
    assert np.abs(res.state.u - u_ref).max() < LINEAR_LIMIT_TOL * 1e-11
    reaction = res.steps[-1].node_fields["reaction_force"].reshape(-1)
    assert np.abs(reaction[fixed_all] - (k_ref @ u_ref)[fixed_all]).max() < 1e-7 * np.abs(reaction).max()


def test_integration_point_stress_agrees_with_the_linear_recovery_engine(problem):
    """Same displacement, same points: this kernel's elastic stress equals ``fea.fem.recovery.strain_stress_ip``."""
    recovery = pytest.importorskip("fea.fem.recovery")
    mesh, _, _, _ = problem
    from fea.nonlinear import ElementKernel

    u = np.random.default_rng(2).uniform(-1.0, 1.0, mesh.n_dof) * 1e-6
    strain_ref, stress_ref = recovery.strain_stress_ip(mesh, {1: STEEL}, u)
    kernel = ElementKernel(mesh, {1: STEEL}, "linear_elastic", threads=1)
    ev = kernel.evaluate(u, kernel.new_state(), tangent=False)
    assert np.abs(ev.stress_ip - stress_ref).max() < 1e-12 * np.abs(stress_ref).max()
    assert np.abs(ev.strain_ip - strain_ref).max() < 1e-12 * np.abs(strain_ref).max()
