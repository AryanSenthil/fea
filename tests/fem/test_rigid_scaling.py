"""Rigid-mode counts and mass properties on badly scaled input: large penalties, slender bodies, far-apart masses."""

import numpy as np
import pytest
import scipy.linalg as la
import scipy.sparse as sp

from fea.core.errors import InputError
from fea.core.materials import Material
from fea.core.mesh import TET_EDGES, Mesh, boundary_tris
from fea.core.testing import box_mesh
from fea.fem.assembly import assemble_stiffness
from fea.fem.rigid import count_rigid_modes, total_mass_and_inertia

STEEL = Material(name="steel", youngs_modulus=210e9, poisson_ratio=0.3, density=7850.0)
DENSE_NULL_TOL = 1e-10  # eigenvalue of the unit-diagonal K counted as zero in the dense cross-check
INERTIA_RTOL = 1e-11  # mass properties against closed form


def close(value, exact, rtol=INERTIA_RTOL) -> bool:
    """Relative comparison with no absolute floor (the numbers here go down to 1e-38)."""
    return abs(value - exact) <= rtol * abs(exact)


def dense_nullity(K) -> int:
    """Independent count: zero eigenvalues of the dense matrix scaled to unit diagonal, plus empty rows."""
    k = K.toarray()
    d = np.diag(k)
    live = d > 0
    s = 1 / np.sqrt(d[live])
    return int((la.eigvalsh(k[np.ix_(live, live)] * s[:, None] * s[None, :]) < DENSE_NULL_TOL).sum() + (~live).sum())


def tets_mesh(corner_sets, bodies) -> Mesh:
    """Straight-sided TET10 elements that share no nodes, one per set of four corners."""
    nodes, tets = [], []
    for corners in corner_sets:
        c = np.asarray(corners, dtype=np.float64)
        tets.append(np.arange(10) + 10 * len(tets))
        nodes.append(np.vstack([c, 0.5 * (c[TET_EDGES[:, 0]] + c[TET_EDGES[:, 1]])]))
    tets = np.array(tets, dtype=np.int32)
    tris, tri_tet, tri_local = boundary_tris(tets)
    return Mesh(nodes=np.vstack(nodes), tets=tets, tet_body=np.asarray(bodies), tris=tris, tri_face=np.ones(len(tris)),
                tri_tet=tri_tet, tri_local=tri_local)


# ------------------------------------------------------------------------------------------ counts
def test_count_small_positive_definite_matrix_with_one_huge_entry():
    """diag(1e20, 1e5, 1e5) is positive definite: no rigid mode, whatever the spread of its diagonal."""
    assert count_rigid_modes(sp.diags([1e20, 1e5, 1e5])) == 0
    assert count_rigid_modes(sp.diags([1e20, 0.0, 1e5])) == 1  # a truly empty row still counts


@pytest.mark.parametrize("factor", [1e8, 1e20, 1e30])
def test_count_with_a_large_penalty(factor):
    """A clamped face held by a penalty leaves no rigid mode, however large the penalty is."""
    mesh = box_mesh((1.0, 1.0, 1.0), (2, 2, 2))
    K = assemble_stiffness(mesh, {1: STEEL})
    fixed = (3 * mesh.face_nodes(1)[:, None] + np.arange(3)).ravel()
    penalty = np.zeros(mesh.n_dof)
    penalty[fixed] = factor * K.diagonal().max()
    Kp = (K + sp.diags(penalty)).tocsr()
    assert dense_nullity(Kp) == 0
    assert count_rigid_modes(Kp) == 0
    # one pinned node by penalty: three rotations about it remain
    one = np.zeros(mesh.n_dof)
    one[:3] = factor * K.diagonal().max()
    assert count_rigid_modes((K + sp.diags(one)).tocsr()) == 3


def test_count_identity_rows_in_a_very_stiff_matrix():
    """Constrained rows set to the identity keep counting as constrained when K itself is 1e16 times larger."""
    mesh = box_mesh((1.0, 1.0, 1.0), (2, 2, 2))
    K = assemble_stiffness(mesh, {1: STEEL}) * 1e16
    fixed = (3 * mesh.face_nodes(1)[:, None] + np.arange(3)).ravel()
    keep = np.ones(mesh.n_dof)
    keep[fixed] = 0.0
    Kc = (sp.diags(keep) @ K @ sp.diags(keep) + sp.diags(1.0 - keep)).tocsr()
    assert dense_nullity(Kc) == 0
    assert count_rigid_modes(Kc) == 0


def test_count_rejects_a_negative_diagonal_next_to_a_huge_entry():
    """A negative diagonal is judged against its own row, so a penalty elsewhere cannot hide it."""
    with pytest.raises(InputError):
        count_rigid_modes(sp.diags([1e20, -1.0, 1e5]))
    assert count_rigid_modes(sp.csr_matrix((0, 0))) == 0


# --------------------------------------------------------------------------------- mass properties
@pytest.mark.parametrize("h", [1e-3, 1e-6, 1e-10])
def test_axial_inertia_of_a_needle(h):
    """Tetrahedron with legs 1, h, h: the inertia about its long axis is 3 m h^2 / 40, however thin it is."""
    mesh = tets_mesh([[(0, 0, 0), (1, 0, 0), (0, h, 0), (0, 0, h)]], [1])
    m, c, inertia = total_mass_and_inertia(mesh, {1: STEEL})
    assert close(m, 7850.0 * h * h / 6.0, 1e-13)
    assert np.allclose(c, [0.25, 0.25 * h, 0.25 * h], rtol=1e-13, atol=0.0)
    assert close(inertia[0, 0], 3.0 * m * h * h / 40.0)
    # transverse axes: m (3/80) (1 + h^2), dominated by the length
    assert close(inertia[1, 1], 3.0 * m * (1.0 + h * h) / 80.0)


@pytest.mark.parametrize("b", [1e-3, 1e-6, 1e-9])
def test_axial_inertia_of_a_wire(b):
    mesh = box_mesh((1.0, b, b), (4, 1, 1))
    m, _, inertia = total_mass_and_inertia(mesh, {1: STEEL})
    assert close(inertia[0, 0], m * (b * b + b * b) / 12.0)
    assert close(inertia[1, 1], m * (1.0 + b * b) / 12.0)


@pytest.mark.parametrize(("separation", "density"), [(2.0**30, 2.0**-80), (1e3, 1e-12), (10.0, 1e-6), (10.0, 1.0)])
def test_inertia_of_two_far_apart_unequal_masses(separation, density):
    """Two unit tetrahedra along x, the second one far away and light: closed form by the parallel-axis theorem."""
    unit = [(0, 0, 0), (1, 0, 0), (0, 1, 0), (0, 0, 1)]
    mesh = tets_mesh([unit, np.array(unit, dtype=np.float64) + [separation, 0.0, 0.0]], [1, 2])
    mats = {1: STEEL.model_copy(update={"density": 1.0}), 2: STEEL.model_copy(update={"density": density})}
    m, c, inertia = total_mass_and_inertia(mesh, mats)
    m1, m2 = 1.0 / 6.0, density / 6.0
    own = (m1 + m2) * 3.0 / 80.0  # second moment of one coordinate about each tetrahedron's own centroid
    pair = m1 * m2 / (m1 + m2) * separation**2  # the two centroids about their common centre
    assert close(m, m1 + m2, 1e-13)
    assert close(c[0], 0.25 + m2 * separation / (m1 + m2), 1e-12)
    assert close(inertia[0, 0], 2.0 * own)
    assert close(inertia[1, 1], 2.0 * own + pair)
    assert close(inertia[2, 2], 2.0 * own + pair)
    # products of inertia of a unit tetrahedron about its centroid: -m (-1/80) for every pair of axes
    assert close(inertia[0, 1], (m1 + m2) / 80.0)


def test_unused_material_with_a_huge_body_id_costs_nothing():
    mesh = box_mesh((1.0, 0.5, 0.25), (1, 1, 1))
    ref = total_mass_and_inertia(mesh, {1: STEEL})
    got = total_mass_and_inertia(mesh, {1: STEEL, 2_000_000_000_000: STEEL})
    assert got[0] == ref[0] and np.array_equal(got[1], ref[1]) and np.array_equal(got[2], ref[2])


def test_bad_rule_degree_is_an_input_error():
    with pytest.raises(InputError):
        total_mass_and_inertia(box_mesh(), {1: STEEL}, rule_degree=9)
