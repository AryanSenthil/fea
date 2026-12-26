"""``coarse_space``: the linear fields of the corner nodes inside the quadratic ones, with supports and ties."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest
import scipy.sparse as sp

from fea.core.errors import InputError
from fea.core.testing import BOX_FACES, box_mesh
from fea.fem.coarse import coarse_space

sys.path.append(str(Path(__file__).resolve().parents[1] / "solvers"))
import low_memory_cases as lc

TOL = 1e-12


def corner_unknowns(mesh, F) -> np.ndarray:
    """The unknowns that sit on corner nodes, looked up one by one."""
    corners = set(mesh.tets[:, :4].ravel().tolist())
    F = sp.csc_array(F)
    return np.array([j for j in range(F.shape[1]) if int(F.indices[F.indptr[j]]) // 3 in corners])


def check_linear_field(model, F, u: np.ndarray, P) -> None:
    """A linear field that the supports allow is given back exactly from its corner values."""
    q = F.T @ u.ravel()
    if F is model.constraints.T:  # the supports allow the field (a tied object is asked by its own test)
        np.testing.assert_allclose(F @ q, u.ravel(), rtol=0, atol=TOL * abs(u).max())
    C = corner_unknowns(model.mesh, F)
    assert P.shape == (model.n, C.size)
    assert abs(P[C] - sp.identity(C.size)).max() <= TOL
    np.testing.assert_allclose(P @ q[C], q, rtol=0, atol=TOL * abs(q).max())


def test_mid_side_values_are_the_means_of_the_corners():
    """The whole matrix against one made by hand, node by node; nothing is held."""
    mesh = box_mesh((1.0, 0.7, 0.4), (2, 1, 1))
    P = coarse_space(mesh, sp.identity(3 * mesh.n_nodes, format="csr")).toarray()
    corners = np.unique(mesh.tets[:, :4])
    column = {int(c): j for j, c in enumerate(corners)}
    want = np.zeros((3 * mesh.n_nodes, 3 * corners.size))
    sides = {4: (0, 1), 5: (1, 2), 6: (0, 2), 7: (0, 3), 8: (1, 3), 9: (2, 3)}  # the TET10 node order, written out
    for tet in mesh.tets:
        for k in range(3):
            for i in range(4):
                want[3 * tet[i] + k, 3 * column[int(tet[i])] + k] = 1.0
            for mid, (a, b) in sides.items():
                want[3 * tet[mid] + k, 3 * column[int(tet[a])] + k] = 0.5
                want[3 * tet[mid] + k, 3 * column[int(tet[b])] + k] = 0.5
    np.testing.assert_allclose(P, want, rtol=0, atol=TOL)


def test_the_small_matrix_is_that_of_linear_elements():
    """``P^T K P`` is the stiffness of the TET4 mesh on the corners, here from scikit-fem."""
    from skfem import Basis, ElementTetP1, ElementVector, MeshTet, asm
    from skfem.models.elasticity import lame_parameters, linear_elasticity

    from fea.fem.assembly import assemble_stiffness

    mesh = box_mesh((0.2, 0.1, 0.1), (3, 2, 2))
    n = int(mesh.tets[:, :4].max()) + 1
    assert n == np.unique(mesh.tets[:, :4]).size  # box_mesh numbers the corners first
    P = coarse_space(mesh, sp.identity(3 * mesh.n_nodes, format="csr"))
    small = P.T @ assemble_stiffness(mesh, {1: lc.steel()}) @ P
    basis = Basis(MeshTet(mesh.nodes[:n].T, mesh.tets[:, :4].T), ElementVector(ElementTetP1()))
    want = asm(linear_elasticity(*lame_parameters(lc.E, 0.3)), basis)
    assert abs(small - want).max() <= TOL * abs(want).max()


def test_fixed_face():
    m = lc.block(3)
    u = m.mesh.nodes[:, :1] * np.array([[1.0, -2.0, 0.5]])  # zero on the held face x = 0
    check_linear_field(m, m.constraints.T, u, coarse_space(m.mesh, m.constraints))


def test_rollers():
    m = lc.rollers(3)
    u = m.mesh.nodes * np.array([1.0, -2.0, 0.5])  # each component zero on the face that holds it
    check_linear_field(m, m.constraints.T, u, m.coarse())


def test_oblique_roller():
    m = lc.oblique(3)
    assert m.constraints.free_dofs is None  # its normal lies along no axis
    slope = 0.3  # the top is z = 0.1 (1 + slope x / 0.1): along it u_z = slope u_x
    u = m.mesh.nodes[:, :1] * np.array([[1.0, -2.0, slope]])
    check_linear_field(m, m.constraints.T, u, m.coarse())


def test_ties_pass_linear_fields_on_to_the_following_side():
    m = lc.tied((2, 2, 1), (3, 3, 2))
    c = m.constraints
    assert c.n_tied_dofs > 0
    u = m.mesh.nodes[:, 2:] * np.array([[1.0, -2.0, 0.5]])  # zero on the held face z = 0
    q = c.F_k.T @ u.ravel()
    np.testing.assert_allclose(c.T @ q, u.ravel(), rtol=0, atol=1e-11 * abs(u).max())  # the tie carries the field
    check_linear_field(m, c.F_k, u, m.coarse())


def test_ties_with_the_kept_map_alone():
    """Without the relation the corners of the following side count as held; the identity at the corners stays."""
    m = lc.tied((2, 2, 1), (3, 3, 2))
    P = coarse_space(m.mesh, m.constraints.F_k)
    C = corner_unknowns(m.mesh, m.constraints.F_k)
    assert P.shape == (m.n, C.size) and abs(P[C] - sp.identity(C.size)).max() <= TOL
    with pytest.raises(InputError, match="one node"):
        coarse_space(m.mesh, m.constraints.T)


def test_heat_has_one_unknown_per_node():
    mesh = box_mesh((1.0, 0.5, 0.5), (3, 2, 2))
    free = np.setdiff1d(np.arange(mesh.n_nodes), mesh.face_nodes(BOX_FACES["x0"]))
    P = coarse_space(mesh, sp.identity(mesh.n_nodes, format="csc")[:, free], components=1)
    at_corner = np.flatnonzero(np.isin(free, mesh.tets[:, :4]))
    assert P.shape == (free.size, at_corner.size)
    assert abs(P[at_corner] - sp.identity(at_corner.size)).max() <= TOL
    t = mesh.nodes[free, 0]
    np.testing.assert_allclose(P @ t[at_corner], t, rtol=0, atol=TOL)


def test_what_it_refuses():
    mesh = box_mesh((1.0, 1.0, 1.0), (1, 1, 1))
    with pytest.raises(InputError, match="components"):
        coarse_space(mesh, sp.identity(3 * mesh.n_nodes), components=2)
    with pytest.raises(InputError, match="rows"):
        coarse_space(mesh, sp.identity(7))
    corners = np.unique(mesh.tets[:, :4])
    free = np.setdiff1d(np.arange(mesh.n_nodes), corners)
    with pytest.raises(InputError) as err:
        coarse_space(mesh, sp.identity(mesh.n_nodes, format="csc")[:, free], components=1)
    assert err.value.code == "coarse_space_empty"
