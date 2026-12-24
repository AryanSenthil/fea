"""The test matrices themselves: the vectorised assembly must reproduce scikit-fem's own elasticity form."""

import gpu_cases
import numpy as np
import pytest

#: Relative agreement (to the largest entry) between the vectorised assembly and scikit-fem's form.
ASSEMBLY_TOL = 1e-12


def test_vectorised_assembly_matches_scikit_fem():
    from skfem import Basis, ElementTetP2, MeshTet

    g = np.linspace(0.0, 0.1, 3)
    z = np.linspace(0.0, 0.02, 2)
    mesh = MeshTet.init_tensor(g, g, z)
    K_ref, vbasis = gpu_cases.reference_stiffness(mesh)
    sbasis = Basis(mesh, ElementTetP2(), intorder=2)
    # scikit-fem numbers vector dofs its own way; map (scalar dof, component) -> vector dof
    perm = np.empty(3 * sbasis.N, dtype=np.int64)
    for c in range(3):
        perm[3 * sbasis.nodal_dofs[0] + c] = vbasis.nodal_dofs[c]
        perm[3 * sbasis.edge_dofs[0] + c] = vbasis.edge_dofs[c]
    case = gpu_cases._assemble(mesh, clamp=lambda x: x[0] < -1.0, load_dir=2, with_mass=False, name="t", info={})
    K_ref = K_ref[perm][:, perm].toarray()
    K = case.K.toarray()
    assert K.shape == K_ref.shape
    assert np.abs(K - K_ref).max() <= ASSEMBLY_TOL * np.abs(K_ref).max()
    # rigid translations carry no strain energy
    t = np.zeros(K.shape[0])
    t[0::3] = 1.0
    assert np.abs(K @ t).max() <= 1e-9 * np.abs(K).max()


@pytest.mark.parametrize("name", ["block", "plate_small", "tube"])
def test_cases_are_symmetric_with_positive_diagonal(name, request):
    case = request.getfixturevalue(name)
    K = case.K
    assert K.dtype == np.float64 and K.has_sorted_indices
    assert abs(K - K.T).max() == 0.0
    assert (K.diagonal() > 0).all()
    assert case.b.shape == (K.shape[0],) and np.linalg.norm(case.b) > 0


def test_mass_shares_the_stiffness_pattern(block):
    assert np.array_equal(block.K.indices, block.M.indices) and np.array_equal(block.K.indptr, block.M.indptr)
    # total mass of the free dofs is below the mass of the cube (the clamped face is removed)
    ones = np.zeros(block.n)
    ones[0::3] = 1.0
    mass = ones @ (block.M @ ones)
    assert 0.9 * 2.7 < mass < 2.7 * 1.0001
