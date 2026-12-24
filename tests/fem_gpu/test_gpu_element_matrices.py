"""Element matrices from the Warp kernels against scikit-fem ``ElementTetP2`` on straight and curved elements."""

import numpy as np
import pytest
from gpu_helpers import curved, rel_diff, skfem_basis, skfem_dof_map, straight_mesh

from fea.fem.gpu import element_matrices
from fea.fem.shape import tet_rule

pytestmark = pytest.mark.gpu

#: Largest |difference| / largest |reference| allowed against scikit-fem.
TOL = {"float64": 1e-12, "float32": 5e-6}
MESHES = {"straight": straight_mesh, "curved": lambda: curved(straight_mesh())}


@pytest.fixture(scope="module", params=sorted(MESHES))
def mesh(request):
    return MESHES[request.param]()


def _local_order_is_ours(basis, mesh, vector):
    """scikit-fem local dof k must sit on our local node k // comps (checked inside ``skfem_dof_map``)."""
    skfem_dof_map(basis, mesh, vector=vector)


@pytest.mark.parametrize("dtype", ["float64", "float32"])
@pytest.mark.parametrize("rule_points", [4, 15])
def test_element_stiffness_matches_skfem(mesh, steel, dtype, rule_points):
    from skfem.models.elasticity import linear_elasticity

    rule = tet_rule(rule_points)
    basis = skfem_basis(mesh, rule, vector=True)
    _local_order_is_ours(basis, mesh, True)
    mat = steel[1]
    reference = linear_elasticity(mat.lame_lambda, mat.shear_modulus).elemental(basis).tolocal()  # (ne, 30, 30)
    ours = element_matrices(mesh, "stiffness", materials=steel, dtype=dtype, rule_points=rule_points)
    assert ours.shape == reference.shape and ours.dtype == np.dtype(dtype)
    assert rel_diff(ours, reference) < TOL[dtype]
    assert np.array_equal(ours, ours.transpose(0, 2, 1))  # bitwise symmetric


@pytest.mark.parametrize("dtype", ["float64", "float32"])
def test_element_conductivity_matches_skfem(mesh, steel, dtype):
    from skfem.models.poisson import laplace

    basis = skfem_basis(mesh, tet_rule(4), vector=False)
    _local_order_is_ours(basis, mesh, False)
    reference = steel[1].conductivity * laplace.elemental(basis).tolocal()
    ours = element_matrices(mesh, "conductivity", materials=steel, dtype=dtype)
    assert rel_diff(ours, reference) < TOL[dtype]
    assert np.array_equal(ours, ours.transpose(0, 2, 1))


@pytest.mark.parametrize("dtype", ["float64", "float32"])
def test_element_mass_matches_skfem(mesh, steel, dtype):
    from skfem.models.poisson import mass

    basis = skfem_basis(mesh, tet_rule(15), vector=False)
    reference = steel[1].density * mass.elemental(basis).tolocal()
    ours = element_matrices(mesh, "mass", materials=steel, dtype=dtype)  # 15 points by default
    assert rel_diff(ours, reference) < TOL[dtype]


def test_explicit_rule_arrays_equal_rule_points(mesh, steel):
    points, weights = tet_rule(14)
    a = element_matrices(mesh, "stiffness", materials=steel, rule=(points, weights))
    b = element_matrices(mesh, "stiffness", materials=steel, rule_points=14)
    assert np.array_equal(a, b)
    # a rule that is not in the table at all: the 4-point rule with permuted points
    order = [2, 0, 3, 1]
    p4, w4 = tet_rule(4)
    c = element_matrices(mesh, "stiffness", materials=steel, rule=(p4[order], w4[order]))
    assert rel_diff(c, element_matrices(mesh, "stiffness", materials=steel)) < 1e-13


def test_element_volume_and_chunking(mesh, steel):
    """Row sums of the mass matrix give rho * V; a tiny chunk size must not change any bit."""
    m = element_matrices(mesh, "mass", materials=steel)
    from fea.fem.elemgeom import tet_geometry

    _, wdet, _ = tet_geometry(mesh.nodes, mesh.tets, *tet_rule(15))
    assert np.allclose(m.sum(axis=(1, 2)), steel[1].density * wdet.sum(axis=1), rtol=1e-13)
    assert np.array_equal(m, element_matrices(mesh, "mass", materials=steel, chunk_elements=7))
