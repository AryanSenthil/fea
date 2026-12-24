"""CPU stiffness and mass assembly: scikit-fem cross-check, rigid modes, patch test, mass, pattern reuse."""

from __future__ import annotations

import numpy as np
import pytest
import scipy.sparse as sp
import scipy.sparse.linalg as spla

from fea.core.errors import InputError, MeshError
from fea.core.materials import Material, get_material
from fea.core.mesh import TET_EDGES, Mesh
from fea.core.testing import box_mesh
from fea.fem import assembly
from fea.fem.assembly import (
    Pattern,
    assemble_mass,
    assemble_on_pattern,
    assemble_stiffness,
    csr_pattern,
    element_mass,
    element_stiffness,
)
from fea.fem.elasticity import b_matrix, d_matrix
from fea.fem.elemgeom import tet_geometry
from fea.fem.shape import tet_rule

# Tolerances (suggestions for the owner to review).
SKFEM_RTOL = 1e-12  # element and global matrices against scikit-fem, relative to the largest entry
RIGID_RTOL = 1e-12  # |K r| relative to max|K| * max|r|
ZERO_EIG_RTOL = 1e-10  # rigid-mode eigenvalues relative to the largest eigenvalue
PATCH_TOL = 1e-10  # patch test: interior displacement error relative to the largest displacement
MASS_RTOL = 1e-12  # total mass against density times volume
BATCH_RTOL = 1e-14  # the same elements computed in a different batch (round-off only)

STEEL = {1: get_material("steel")}


def distorted(mesh: Mesh, *, corner: float = 0.12, mid: float = 0.04, seed: int = 0, boundary: bool = False) -> Mesh:
    """Move corner nodes at random, re-centre the mid-edge nodes, then push those off-centre (curved edges).

    Amplitudes are fractions of the cell size. ``boundary=False`` keeps the box surface in place.
    """
    rng = np.random.default_rng(seed)
    size = np.asarray(mesh.meta["size"], dtype=float)
    h = float((size / np.asarray(mesh.meta["divisions"])).min())
    nodes = mesh.nodes.copy()
    free = np.ones(mesh.n_nodes, dtype=bool)
    if not boundary:
        free[np.unique(mesh.tris)] = False
    is_corner = np.zeros(mesh.n_nodes, dtype=bool)
    is_corner[np.unique(mesh.tets[:, :4])] = True
    move = free & is_corner
    nodes[move] += corner * h * rng.uniform(-1, 1, (int(move.sum()), 3))
    for a, (i, j) in enumerate(TET_EDGES, start=4):
        nodes[mesh.tets[:, a]] = 0.5 * (nodes[mesh.tets[:, i]] + nodes[mesh.tets[:, j]])
    move = free & ~is_corner
    nodes[move] += mid * h * rng.uniform(-1, 1, (int(move.sum()), 3))
    out = Mesh(nodes=nodes, tets=mesh.tets, tet_body=mesh.tet_body, tris=mesh.tris, tri_face=mesh.tri_face,
               tri_tet=mesh.tri_tet, tri_local=mesh.tri_local, meta=dict(mesh.meta))
    out.validate()
    return out


def rel_diff(a, b) -> float:
    a = a.toarray() if sp.issparse(a) else np.asarray(a)
    b = b.toarray() if sp.issparse(b) else np.asarray(b)
    return float(np.abs(a - b).max() / np.abs(b).max())


def rigid_modes(nodes: np.ndarray) -> np.ndarray:
    """Three translations and three small rotations about the centroid: (3 n, 6)."""
    x = nodes - nodes.mean(axis=0)
    modes = np.zeros((nodes.shape[0], 3, 6))
    for k in range(3):
        modes[:, k, k] = 1.0
        axis = np.zeros(3)
        axis[k] = 1.0
        modes[:, :, 3 + k] = np.cross(axis, x)
    return modes.reshape(-1, 6)


# --------------------------------------------------------------- scikit-fem
def skfem_system(nodes: np.ndarray, tets: np.ndarray, rule_points: int):
    """A scikit-fem vector P2 basis on the same quadratic elements, and the dof map to our numbering.

    scikit-fem renumbers the nodes (corner nodes first, then one dof set per mesh edge in its own edge
    order). Inside an element its dof ``3 a + c`` belongs to local node ``a`` in the same local order
    as ours (corners, then edges 0-1, 1-2, 0-2, 0-3, 1-3, 2-3) and component ``c``. The returned
    ``perm`` has ``perm[3 * node + c] = scikit-fem dof``; it is checked against the dof locations.
    """
    skfem = pytest.importorskip("skfem")
    pts, w = tet_rule(rule_points)
    m = skfem.MeshTet2(doflocs=np.ascontiguousarray(nodes.T), t=np.ascontiguousarray(tets.T.astype(np.int64)))
    basis = skfem.Basis(m, skfem.ElementVector(skfem.ElementTetP2()), quadrature=(np.ascontiguousarray(pts.T), w))
    perm = np.full(3 * nodes.shape[0], -1, dtype=np.int64)
    ours = (3 * tets[:, :, None] + np.arange(3)).reshape(len(tets), 30)  # (ne, 30)
    perm[ours.T] = basis.element_dofs  # (30, ne), skfem local dof = 3 a + c
    used = np.unique(tets)
    for c in range(3):
        assert np.allclose(basis.doflocs[:, perm[3 * used + c]].T, nodes[used], rtol=0.0, atol=1e-14)
    assert np.unique(perm[perm >= 0]).size == 3 * used.size == basis.N
    return basis, perm


def skfem_stiffness(nodes, tets, material: Material, rule_points: int = 4) -> np.ndarray:
    from skfem.models.elasticity import lame_parameters, linear_elasticity

    basis, perm = skfem_system(nodes, tets, rule_points)
    K = linear_elasticity(*lame_parameters(material.youngs_modulus, material.poisson_ratio)).assemble(basis)
    return sp.csr_matrix(K)[perm][:, perm]


def skfem_mass(nodes, tets, density: float, rule_points: int) -> np.ndarray:
    from skfem import BilinearForm
    from skfem.helpers import dot

    basis, perm = skfem_system(nodes, tets, rule_points)
    M = BilinearForm(lambda u, v, w: density * dot(u, v)).assemble(basis)
    return sp.csr_matrix(M)[perm][:, perm]


@pytest.mark.parametrize("curved", [False, True], ids=["straight", "curved"])
def test_element_stiffness_matches_skfem(curved):
    mesh = distorted(box_mesh((1.0, 0.8, 0.6), (2, 2, 2)), mid=0.05 if curved else 0.0, seed=3, boundary=True)
    mat = get_material("aluminum_6061_t6")
    Ke = element_stiffness(mesh, {1: mat})
    assert Ke.shape == (mesh.n_tets, 30, 30)
    worst = 0.0
    for e in range(0, mesh.n_tets, 4):  # 12 elements, each as its own one-element scikit-fem mesh
        local_nodes = mesh.nodes[mesh.tets[e]]
        ref = skfem_stiffness(local_nodes, np.arange(10).reshape(1, 10), mat).toarray()
        worst = max(worst, rel_diff(Ke[e], ref))
    assert worst < SKFEM_RTOL


@pytest.mark.parametrize("rule_points", [4, 15])
def test_global_stiffness_matches_skfem_on_curved_mesh(rule_points):
    mesh = distorted(box_mesh((1.0, 0.8, 0.6), (3, 2, 2)), seed=4, boundary=True)
    mat = get_material("steel")
    K = assemble_stiffness(mesh, {1: mat}, rule_points=rule_points)
    ref = skfem_stiffness(mesh.nodes, mesh.tets, mat, rule_points)
    assert K.shape == ref.shape == (mesh.n_dof, mesh.n_dof)
    assert rel_diff(K, ref) < SKFEM_RTOL


@pytest.mark.parametrize("rule_points", [4, 15])
def test_global_mass_matches_skfem_on_curved_mesh(rule_points):
    mesh = distorted(box_mesh((1.0, 0.8, 0.6), (3, 2, 2)), seed=5, boundary=True)
    M = assemble_mass(mesh, STEEL, rule_points=rule_points)
    ref = skfem_mass(mesh.nodes, mesh.tets, STEEL[1].density, rule_points)
    assert rel_diff(M, ref) < SKFEM_RTOL


def test_element_stiffness_is_sum_of_bt_d_b():
    mesh = distorted(box_mesh((1.0, 1.0, 1.0), (2, 1, 1)), seed=6, boundary=True)
    pts, w = tet_rule(4)
    dN_dx, wdet, _ = tet_geometry(mesh.nodes, mesh.tets, pts, w)
    B = b_matrix(dN_dx)
    ref = np.einsum("eqki,kl,eqlj,eq->eij", B, d_matrix(STEEL[1]), B, wdet)
    Ke = element_stiffness(mesh, STEEL)
    assert rel_diff(Ke, ref) < 1e-13
    assert np.array_equal(Ke, Ke.transpose(0, 2, 1))  # exactly symmetric


def test_element_selection():
    mesh = box_mesh((1.0, 1.0, 1.0), (2, 2, 1))
    Ke = element_stiffness(mesh, STEEL)
    # a different batch may differ in the last bits (NumPy picks its summation order per batch shape)
    idx = np.array([5, 0, 17])
    assert rel_diff(element_stiffness(mesh, STEEL, tets=idx), Ke[idx]) < BATCH_RTOL
    assert rel_diff(element_stiffness(mesh, STEEL, tets=slice(3, 9)), Ke[3:9]) < BATCH_RTOL
    mask = np.zeros(mesh.n_tets, dtype=bool)
    mask[[2, 7]] = True
    assert rel_diff(element_stiffness(mesh, STEEL, tets=mask), Ke[[2, 7]]) < BATCH_RTOL
    assert rel_diff(element_mass(mesh, STEEL, tets=idx), element_mass(mesh, STEEL)[idx]) < BATCH_RTOL
    assert element_stiffness(mesh, STEEL, tets=np.array([], dtype=int)).shape == (0, 30, 30)
    with pytest.raises(InputError):
        element_stiffness(mesh, STEEL, tets=[mesh.n_tets])


# ------------------------------------------------- structure of the matrix
def test_stiffness_is_canonical_csr_and_matches_dense_sum():
    mesh = distorted(box_mesh((1.0, 2.0, 3.0), (3, 2, 2)), seed=7)
    K = assemble_stiffness(mesh, STEEL)
    assert isinstance(K, sp.csr_matrix) and K.dtype == np.float64 and K.shape == (mesh.n_dof, mesh.n_dof)
    check = sp.csr_matrix((K.data, K.indices, K.indptr), shape=K.shape)  # recompute the flags
    assert check.has_sorted_indices and check.has_canonical_format
    Ke = element_stiffness(mesh, STEEL)
    dofs = (3 * mesh.tets[:, :, None] + np.arange(3)).reshape(-1, 30)
    dense = np.zeros(K.shape)
    for e in range(mesh.n_tets):
        dense[np.ix_(dofs[e], dofs[e])] += Ke[e]
    assert np.array_equal(K.toarray(), dense)  # same additions in the same order


@pytest.mark.parametrize("curved", [False, True], ids=["straight", "curved"])
def test_rigid_body_modes_symmetry_and_semidefiniteness(curved):
    mesh = box_mesh((1.0, 0.8, 0.6), (2, 2, 2))
    if curved:
        mesh = distorted(mesh, seed=8, boundary=True)
    K = assemble_stiffness(mesh, STEEL)
    assert (K != K.T).nnz == 0  # exactly symmetric
    R = rigid_modes(mesh.nodes)
    residual = np.abs(K @ R).max() / (np.abs(K.data).max() * np.abs(R).max())
    assert residual < RIGID_RTOL
    eig = np.linalg.eigvalsh(K.toarray())
    assert np.abs(eig[:6]).max() < ZERO_EIG_RTOL * eig[-1]  # six rigid modes
    assert eig[6] > 1e-6 * eig[-1]  # and only six


def patch_error(mesh: Mesh, material: Material, rule_points: int) -> tuple[float, float]:
    """Impose a linear displacement on the boundary, solve the interior, return the relative errors.

    Returns (largest interior displacement error / largest displacement,
    largest interior nodal force of the exact field / largest nodal force).
    """
    K = assemble_stiffness(mesh, {1: material}, rule_points=rule_points)
    rng = np.random.default_rng(10)
    grad = 1e-3 * rng.uniform(-1, 1, (3, 3))  # strain and rotation
    exact = (mesh.nodes @ grad.T + 1e-3 * rng.uniform(-1, 1, 3)).ravel()
    on_boundary = np.zeros(mesh.n_nodes, dtype=bool)
    on_boundary[np.unique(mesh.tris)] = True
    fixed = np.repeat(on_boundary, 3)
    free = ~fixed
    assert free.sum() > 300
    u = exact.copy()
    u[free] = spla.spsolve(K[free][:, free].tocsc(), -(K[free][:, fixed] @ exact[fixed]))
    force = K @ exact
    return float(np.abs(u - exact).max() / np.abs(exact).max()), float(np.abs(force[free]).max() / np.abs(force).max())


@pytest.mark.parametrize("nu", [0.0, 0.3, 0.49])
def test_patch_test_on_distorted_straight_sided_mesh(nu):
    # interior corner nodes moved at random, mid-edge nodes on the edge midpoints: the 4-point rule is exact
    mesh = distorted(box_mesh((1.0, 0.8, 0.6), (4, 3, 3)), corner=0.2, mid=0.0, seed=9)
    mat = Material(name="m", youngs_modulus=70e9, poisson_ratio=nu, density=2700.0)
    error, force = patch_error(mesh, mat, rule_points=4)
    assert error < PATCH_TOL
    assert force < PATCH_TOL


@pytest.mark.parametrize("rule_points", [14, 15, 24])
def test_patch_test_on_curved_mesh_needs_a_degree_three_rule(rule_points):
    # curved edges: w det(J) dN/dx is a cubic polynomial, so the rule must be exact to degree 3
    mesh = distorted(box_mesh((1.0, 0.8, 0.6), (4, 3, 3)), seed=9)
    error, force = patch_error(mesh, get_material("aluminum_6061_t6"), rule_points=rule_points)
    assert error < PATCH_TOL
    assert force < PATCH_TOL


def test_four_point_rule_does_not_pass_the_patch_test_on_curved_elements():
    # A property of the rule (and so of CalculiX C3D10), not a defect of this code: it is exact only to
    # degree 2. The error scales with how far the mid-edge nodes sit from the edge midpoints.
    box = box_mesh((1.0, 0.8, 0.6), (4, 3, 3))
    mat = get_material("aluminum_6061_t6")
    large, _ = patch_error(distorted(box, mid=0.04, seed=9), mat, rule_points=4)
    small, _ = patch_error(distorted(box, mid=0.004, seed=9), mat, rule_points=4)
    assert 1e-6 < large < 1e-2
    assert small < 0.2 * large


def test_two_bodies_use_their_own_materials():
    base = box_mesh((2.0, 1.0, 1.0), (2, 1, 1))
    body = np.where(base.nodes[base.tets[:, :4]].mean(axis=1)[:, 0] < 1.0, 1, 2).astype(np.int32)
    mesh = Mesh(nodes=base.nodes, tets=base.tets, tet_body=body, tris=base.tris, tri_face=base.tri_face,
                tri_tet=base.tri_tet, tri_local=base.tri_local, meta=dict(base.meta))
    mats = {1: get_material("steel"), 2: get_material("abs")}
    Ke = element_stiffness(mesh, mats)
    for b in (1, 2):
        one = Mesh(nodes=base.nodes, tets=base.tets, tet_body=np.full(base.n_tets, b), tris=base.tris,
                   tri_face=base.tri_face, tri_tet=base.tri_tet, tri_local=base.tri_local)
        assert np.array_equal(Ke[body == b], element_stiffness(one, mats)[body == b])
    # global: mixed chunks give the same matrix as the element sum; mass is rho_1 V_1 + rho_2 V_2
    K = assemble_stiffness(mesh, mats)
    x = np.random.default_rng(0).uniform(-1, 1, mesh.n_dof)
    ue = x.reshape(-1, 3)[mesh.tets].reshape(-1, 30)
    energy = np.einsum("ei,eij,ej->", ue, Ke, ue)
    assert x @ (K @ x) == pytest.approx(energy, rel=1e-12)
    M = assemble_mass(mesh, mats)
    ones = np.tile([1.0, 0.0, 0.0], mesh.n_nodes)
    assert ones @ (M @ ones) == pytest.approx(7850.0 * 1.0 + 1040.0 * 1.0, rel=MASS_RTOL)
    with pytest.raises(InputError) as err:
        assemble_stiffness(mesh, {1: mats[1]})
    assert err.value.code == "missing_material"


# --------------------------------------------------------------------- mass
def test_element_mass_closed_form_for_a_straight_tetrahedron():
    mesh = distorted(box_mesh((1.0, 1.0, 1.0), (1, 1, 1)), mid=0.0, boundary=True, seed=11)
    rho = STEEL[1].density
    vol = mesh.corner_volumes()
    Me = element_mass(mesh, STEEL)
    # exact consistent mass of a straight TET10: diagonal rho V / 70 at corners, 8 rho V / 105 at mid-edges
    assert np.abs(Me[:, range(4), range(4)] / (rho * vol[:, None]) - 1.0 / 70.0).max() < 1e-14
    assert np.abs(Me[:, range(4, 10), range(4, 10)] / (rho * vol[:, None]) - 8.0 / 105.0).max() < 1e-14
    assert np.abs(Me.sum(axis=(1, 2)) / (rho * vol) - 1.0).max() < 1e-13
    assert np.array_equal(Me, Me.transpose(0, 2, 1))
    assert np.abs(element_mass(mesh, STEEL, rule_points=24) / Me - 1.0).max() < 1e-12  # 15 points are already exact
    # the 4-point rule that CalculiX uses under-integrates: 1/100 and (5 - sqrt 5)/50 = 0.05528 instead
    M4 = element_mass(mesh, STEEL, rule_points=4)
    assert np.abs(M4[:, range(4), range(4)] / (rho * vol[:, None]) - 0.01).max() < 1e-14
    assert np.abs(M4[:, range(4, 10), range(4, 10)] / (rho * vol[:, None]) - (5.0 - np.sqrt(5.0)) / 50.0).max() < 1e-14
    assert np.linalg.matrix_rank(M4[0]) == 4


@pytest.mark.parametrize("curved", [False, True], ids=["straight", "curved"])
@pytest.mark.parametrize("lumped", [False, True], ids=["consistent", "lumped"])
def test_total_mass_is_density_times_volume(curved, lumped):
    mesh = box_mesh((0.4, 0.3, 0.2), (3, 2, 2))
    if curved:
        mesh = distorted(mesh, seed=12, boundary=True)
        pts, w = tet_rule(24)  # det J is cubic in the reference coordinates: integrated exactly
        volume = float(tet_geometry(mesh.nodes, mesh.tets, pts, w)[1].sum())
    else:
        volume = 0.4 * 0.3 * 0.2
    rho = STEEL[1].density
    M = assemble_mass(mesh, STEEL, lumped=lumped)
    assert isinstance(M, sp.csr_matrix) and M.shape == (mesh.n_dof, mesh.n_dof)
    assert (M != M.T).nnz == 0
    for c in range(3):
        unit = np.zeros(mesh.n_dof)
        unit[c::3] = 1.0
        assert unit @ (M @ unit) == pytest.approx(rho * volume, rel=MASS_RTOL)
    cross = np.zeros(mesh.n_dof)
    cross[1::3] = 1.0
    unit = np.zeros(mesh.n_dof)
    unit[0::3] = 1.0
    assert unit @ (M @ cross) == 0.0  # components do not couple
    if lumped:
        assert M.nnz == mesh.n_dof and np.array_equal(M.indices, np.arange(mesh.n_dof))
        assert M.data.min() > 0.0  # HRZ lumping keeps every nodal mass positive
    else:
        eig = np.linalg.eigvalsh(M.toarray())
        assert eig[0] > 0.0  # the 15-point consistent mass is positive definite


def test_lumped_element_mass_is_hrz():
    mesh = distorted(box_mesh((1.0, 1.0, 1.0), (1, 1, 1)), boundary=True, seed=13)
    Me = element_mass(mesh, STEEL)
    Ml = element_mass(mesh, STEEL, lumped=True)
    diag = Me[:, range(10), range(10)]
    assert Ml.shape == (mesh.n_tets, 10)
    assert np.abs(Ml / (diag * (Me.sum(axis=(1, 2)) / diag.sum(axis=1))[:, None]) - 1.0).max() < 1e-13
    # straight tetrahedron: the exact diagonal 1/70 (corner) : 8/105 (mid-edge), scaled to sum to one
    straight = distorted(box_mesh((1.0, 1.0, 1.0), (1, 1, 1)), mid=0.0, boundary=True, seed=13)
    share = element_mass(straight, STEEL, lumped=True) / (STEEL[1].density * straight.corner_volumes())[:, None]
    total = 4.0 / 70.0 + 6.0 * 8.0 / 105.0
    assert np.abs(share[:, :4] - (1.0 / 70.0) / total).max() < 1e-14
    assert np.abs(share[:, 4:] - (8.0 / 105.0) / total).max() < 1e-14


def test_consistent_mass_layout_matches_kron():
    mesh = distorted(box_mesh((1.0, 1.0, 1.0), (2, 2, 1)), seed=14)
    pattern = csr_pattern(mesh, 1)
    M = assemble_mass(mesh, STEEL, pattern=pattern)
    Me = element_mass(mesh, STEEL)
    nodal = pattern.matrix(assemble_on_pattern(pattern, lambda sl: Me[sl]))
    ref = sp.kron(nodal, sp.identity(3), format="csr")
    assert (M != ref).nnz == 0
    assert M.nnz == 3 * nodal.nnz  # no stored zeros between components
    check = sp.csr_matrix((M.data, M.indices, M.indptr), shape=M.shape)
    assert check.has_sorted_indices and check.has_canonical_format


# ------------------------------------------------------------------ pattern
@pytest.mark.parametrize("d", [1, 2, 3])
def test_pattern_maps_every_element_entry_to_its_row_and_column(d):
    mesh = box_mesh((1.0, 1.0, 1.0), (3, 2, 2))
    p = csr_pattern(mesh, d)
    assert isinstance(p, Pattern) and p.shape == (d * mesh.n_nodes, d * mesh.n_nodes)
    assert p.indptr[0] == 0 and p.indptr[-1] == p.nnz and np.all(np.diff(p.indptr) > 0)
    rows_of = np.repeat(np.arange(p.n_dof), np.diff(p.indptr))  # row of every stored entry
    inside_row = np.diff(p.indices.astype(np.int64))
    assert np.all(inside_row[rows_of[1:] == rows_of[:-1]] > 0)  # sorted, no duplicates
    slots = p.slots(slice(0, mesh.n_tets))
    assert slots.shape == (mesh.n_tets, 10 * d, 10 * d)
    dofs = (d * mesh.tets[:, :, None] + np.arange(d)).reshape(mesh.n_tets, 10 * d)
    assert np.array_equal(rows_of[slots], np.broadcast_to(dofs[:, :, None], slots.shape))
    assert np.array_equal(p.indices[slots], np.broadcast_to(dofs[:, None, :], slots.shape))
    # every stored entry is reached by some element, so the pattern holds nothing extra
    assert np.unique(slots).size == p.nnz
    assert np.array_equal(p.slots(np.array([4, 1])), slots[[4, 1]])


def test_reassembly_on_a_pattern_with_new_coordinates_and_materials():
    mesh = box_mesh((1.0, 0.8, 0.6), (3, 2, 2))
    pattern = csr_pattern(mesh, 3)
    K0 = assemble_stiffness(mesh, STEEL, pattern=pattern)
    fresh = assemble_stiffness(mesh, STEEL)
    assert np.array_equal(K0.data, fresh.data) and np.array_equal(K0.indices, fresh.indices)
    moved = distorted(mesh, seed=15)  # same connectivity, new coordinates
    other = {1: get_material("copper")}
    K1 = assemble_stiffness(moved, other, pattern=pattern)
    fresh1 = assemble_stiffness(moved, other)
    assert np.array_equal(K1.data, fresh1.data) and np.array_equal(K1.indptr, fresh1.indptr)
    # the returned matrix owns its structure: changing it in place leaves the pattern intact
    K1.data[:] = 0.0
    K1.eliminate_zeros()
    assert pattern.nnz == fresh.nnz and np.array_equal(pattern.indices, fresh.indices)


def test_pattern_mismatch_is_reported():
    mesh = box_mesh((1.0, 1.0, 1.0), (2, 2, 2))
    other = box_mesh((1.0, 1.0, 1.0), (2, 2, 1))
    with pytest.raises(InputError) as err:
        assemble_stiffness(mesh, STEEL, pattern=csr_pattern(other, 3))
    assert err.value.code == "pattern_mismatch"
    with pytest.raises(InputError):
        assemble_stiffness(mesh, STEEL, pattern=csr_pattern(mesh, 1))
    with pytest.raises(InputError):
        assemble_mass(mesh, STEEL, pattern=csr_pattern(mesh, 3))
    with pytest.raises(InputError):
        csr_pattern(mesh, 0)
    with pytest.raises(InputError):
        assemble_on_pattern(csr_pattern(mesh, 1), lambda sl: np.zeros((sl.stop - sl.start, 30, 30)))


def test_thread_count_does_not_change_a_single_bit(monkeypatch):
    mesh = distorted(box_mesh((1.0, 0.8, 0.6), (3, 3, 2)), seed=16)
    whole = (assemble_stiffness(mesh, STEEL), assemble_mass(mesh, STEEL), assemble_mass(mesh, STEEL, lumped=True))
    monkeypatch.setattr(assembly, "CHUNK_ELEMENTS", 7)  # 16 chunks, most of them waiting on each other
    K = assemble_stiffness(mesh, STEEL, threads=1)
    M = assemble_mass(mesh, STEEL, threads=1)
    L = assemble_mass(mesh, STEEL, lumped=True, threads=1)
    for threads in (1, 3, 8):
        assert np.array_equal(assemble_stiffness(mesh, STEEL, threads=threads).data, K.data)
        assert np.array_equal(assemble_mass(mesh, STEEL, threads=threads).data, M.data)
        assert np.array_equal(assemble_mass(mesh, STEEL, lumped=True, threads=threads).data, L.data)
    # another chunk size may change the last bits, nothing more
    for chunked, one in zip((K, M, L), whole, strict=True):
        assert rel_diff(chunked, one) < BATCH_RTOL
    assert (K != K.T).nnz == 0


def test_errors_carry_codes():
    mesh = box_mesh((1.0, 1.0, 1.0), (2, 1, 1))
    with pytest.raises(InputError) as err:
        assemble_stiffness(mesh, STEEL, rule_points=5)
    assert err.value.code == "bad_rule"
    with pytest.raises(InputError):
        assemble_mass(mesh, {})
    # an inverted element is reported from inside the worker threads
    bad = mesh.tets.copy()
    bad[3] = bad[3, [0, 2, 1, 3, 6, 5, 4, 7, 9, 8]]  # mirror image: corners 1 and 2 swapped with their edges
    flipped = Mesh(nodes=mesh.nodes, tets=bad, tet_body=mesh.tet_body, tris=mesh.tris, tri_face=mesh.tri_face,
                   tri_tet=mesh.tri_tet, tri_local=mesh.tri_local)
    with pytest.raises(MeshError):
        assemble_stiffness(flipped, STEEL, threads=4)
