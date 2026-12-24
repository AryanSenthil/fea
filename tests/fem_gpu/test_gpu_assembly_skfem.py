"""Assembled GPU matrices against scikit-fem, with scikit-fem's dof numbering mapped explicitly to ours."""

import numpy as np
import pytest
import scipy.sparse as sp
from gpu_helpers import (
    curved,
    rel_diff,
    skfem_basis,
    skfem_dof_map,
    skfem_matrix,
    straight_mesh,
    two_body_mesh,
)

from fea.fem.gpu import assemble_conductivity, assemble_mass, assemble_stiffness
from fea.fem.shape import tet_rule

pytestmark = pytest.mark.gpu

#: Largest |difference| / largest |reference| allowed against scikit-fem.
TOL = {"float64": 1e-12, "float32": 5e-6}
MESHES = {"straight": straight_mesh, "curved": lambda: curved(straight_mesh())}


@pytest.fixture(scope="module", params=sorted(MESHES))
def mesh(request):
    return MESHES[request.param]()


def _same_or_superset_pattern(ours: sp.csr_matrix, reference: sp.csr_matrix) -> bool:
    """scikit-fem drops exact zeros; every entry it keeps must be stored by us."""
    mask = ours.copy()
    mask.data[:] = 1.0
    ref = reference.copy()
    ref.data[:] = 1.0
    return (ref - ref.multiply(mask)).nnz == 0


@pytest.mark.parametrize("dtype", ["float64", "float32"])
def test_stiffness_matches_skfem(mesh, steel, dtype):
    from skfem.models.elasticity import linear_elasticity

    basis = skfem_basis(mesh, tet_rule(4), vector=True)
    perm = skfem_dof_map(basis, mesh, vector=True)
    mat = steel[1]
    reference = skfem_matrix(linear_elasticity(mat.lame_lambda, mat.shear_modulus), basis, perm, (mesh.n_dof, mesh.n_dof))
    K = assemble_stiffness(mesh, steel, dtype=dtype)
    assert K.shape == (mesh.n_dof, mesh.n_dof) and K.dtype == np.dtype(dtype) and K.format == "csr"
    assert rel_diff(K, reference) < TOL[dtype]
    assert _same_or_superset_pattern(K, reference)


@pytest.mark.parametrize("dtype", ["float64", "float32"])
def test_conductivity_matches_skfem(mesh, steel, dtype):
    from skfem.models.poisson import laplace

    basis = skfem_basis(mesh, tet_rule(4), vector=False)
    perm = skfem_dof_map(basis, mesh, vector=False)
    reference = steel[1].conductivity * skfem_matrix(laplace, basis, perm, (mesh.n_nodes, mesh.n_nodes))
    C = assemble_conductivity(mesh, steel, dtype=dtype)
    assert C.shape == (mesh.n_nodes, mesh.n_nodes)
    assert rel_diff(C, reference) < TOL[dtype]


@pytest.mark.parametrize("dtype", ["float64", "float32"])
def test_mass_matches_skfem(mesh, steel, dtype):
    from skfem.models.poisson import mass

    basis = skfem_basis(mesh, tet_rule(15), vector=False)
    perm = skfem_dof_map(basis, mesh, vector=False)
    scalar = steel[1].density * skfem_matrix(mass, basis, perm, (mesh.n_nodes, mesh.n_nodes))
    reference = sp.kron(scalar, sp.identity(3), format="csr")  # dof = 3 * node + component
    M = assemble_mass(mesh, steel, dtype=dtype)
    assert M.shape == (mesh.n_dof, mesh.n_dof)
    assert rel_diff(M, reference) < TOL[dtype]
    assert M.nnz == reference.nnz  # the mass has no accidental zeros, so the patterns must agree exactly
    assert np.array_equal(M.indices, reference.indices) and np.array_equal(M.indptr, reference.indptr)


def test_two_materials_match_skfem(two_materials):
    """Per-element constants: each body is assembled by scikit-fem with its own Lame parameters."""
    from skfem.models.elasticity import linear_elasticity

    mesh = two_body_mesh()
    assert set(mesh.body_ids()) == {1, 2}
    reference = sp.csr_matrix((mesh.n_dof, mesh.n_dof))
    for body, mat in two_materials.items():
        basis = skfem_basis(mesh, tet_rule(4), vector=True, elements=mesh.body_tets(body))
        perm = skfem_dof_map(basis, mesh, vector=True)
        reference = reference + skfem_matrix(linear_elasticity(mat.lame_lambda, mat.shear_modulus), basis, perm, reference.shape)
    K = assemble_stiffness(mesh, two_materials)
    assert rel_diff(K, reference) < TOL["float64"]
