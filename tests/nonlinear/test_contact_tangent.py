"""The force and the stiffness of the contact by themselves: differences, symmetry, balance and rigid motion."""

from __future__ import annotations

import contact_cases as cc
import numpy as np
import pytest
import tie_nl_cases as tc
from nonlinear_helpers import rotation_matrix

#: Stiffness against central differences of the force (measured 1e-13 to 5e-9), asymmetry over the largest entry, force and torque in
#: total over the sum of the sizes of the nodal forces, and the change of a gap under a rigid motion over the size of the model.
DIFFERENCE_TOL, SYMMETRY_TOL, BALANCE_TOL, RIGID_TOL = 1.0e-7, 1.0e-13, 1.0e-13, 1.0e-12
TURN = rotation_matrix((1.0, 2.0, 0.5), 0.6)


def pressed(finite: bool, turned: bool, closed: int, following: str = "b"):
    """A set and a displacement at which ``closed`` points at one corner of the joint are closed and no other point is near to it."""
    mesh = tc.two_blocks()
    turn = TURN if turned else np.eye(3)
    if turned:
        mesh = tc.moved(mesh, turn)
    contacts = cc.contact_set(mesh, cc.guided(), finite=finite, following=following)
    upper = tc.body_nodes(mesh, 2)
    local = (mesh.nodes[upper] - mesh.nodes[upper].mean(axis=0)) @ turn
    u = np.zeros((mesh.n_nodes, 3))
    u[upper] = 1e-3 * (local[:, :1] + 0.7 * local[:, 1:2]) * turn[:, 2]
    gap = np.sort(contacts.gap(u))
    u[upper] -= 0.5 * (gap[closed - 1] + gap[closed]) * turn[:, 2]
    return contacts, u.ravel()


@pytest.mark.parametrize("closed", [3, 40])
@pytest.mark.parametrize("following", ["a", "b"])
@pytest.mark.parametrize("turned", [False, True], ids=["flat", "tilted"])
@pytest.mark.parametrize("finite", [False, True], ids=["small", "large"])
def test_the_stiffness_is_the_derivative_of_the_force(finite, turned, following, closed):
    contacts, u = pressed(finite, turned, closed, following)
    at = contacts.evaluate(u, tangent=True)
    assert at.n_closed == closed and at.closing_force is None
    step = 0.02 * np.abs(contacts.gap(u)).min()
    move = np.random.default_rng(1).uniform(-1.0, 1.0, u.size)
    plus, minus = (contacts.evaluate(u + sign * step * move, tangent=False) for sign in (1.0, -1.0))
    assert np.array_equal(plus.closed, minus.closed) and np.array_equal(plus.closed, at.closed)  # across a change the slope jumps
    slope, product = (plus.force - minus.force) / (2.0 * step), at.matrix @ move
    error = np.linalg.norm(slope - product) / np.linalg.norm(product)
    print(f"\ndifference {error:.1e}")
    assert error < DIFFERENCE_TOL
    assert np.array_equal(at.times(move), product) or np.allclose(at.times(move), product, rtol=1e-13)


@pytest.mark.parametrize("turned", [False, True], ids=["flat", "tilted"])
@pytest.mark.parametrize("finite", [False, True], ids=["small", "large"])
def test_the_stiffness_is_symmetric_and_the_forces_balance(finite, turned):
    contacts, u = pressed(finite, turned, 40)
    ev = contacts.evaluate(u, tangent=True)
    k = ev.matrix
    assert abs(k - k.T).max() < SYMMETRY_TOL * abs(k).max()
    force = ev.force.reshape(-1, 3)
    size = np.linalg.norm(force, axis=1).sum()
    assert np.linalg.norm(force.sum(axis=0)) < BALANCE_TOL * size
    if finite:  # with small deformation the forces act at the places of the undeformed bodies, a gap apart
        at = contacts.mesh.nodes + u.reshape(-1, 3)
        centre = at.mean(axis=0)
        assert np.linalg.norm(np.cross(at - centre, force).sum(axis=0)) < BALANCE_TOL * size * np.linalg.norm(np.ptp(at, axis=0))


def test_with_small_deformation_the_torque_balances_on_faces_that_touch():
    contacts, u = pressed(False, True, 40)
    force = contacts.evaluate(u, tangent=False).force.reshape(-1, 3)
    at = contacts.mesh.nodes - contacts.mesh.nodes.mean(axis=0)
    size = np.linalg.norm(force, axis=1).sum() * np.linalg.norm(np.ptp(at, axis=0))
    assert np.linalg.norm(np.cross(at, force).sum(axis=0)) < BALANCE_TOL * size


def test_a_rigid_motion_of_both_bodies_changes_no_gap():
    """Large deformation, on flat and on curved facets."""
    for mesh, spec in ((tc.two_blocks(gap=1e-4), cc.guided()),
                       (cc.rings((1, 4, 1), (1, 6, 1)), cc.study([], [cc.touching((cc.INNER_SIDE,), (cc.OUTER_SIDE,))]))):
        contacts = cc.contact_set(mesh, spec, finite=True)
        turn = rotation_matrix((3.0, 1.0, 2.0), 1.3)
        u = mesh.nodes @ turn.T + [0.02, -0.01, 0.03] - mesh.nodes
        change = np.abs(contacts.gap(u) - contacts.start_gap).max()
        print(f"\nchange of a gap {change / np.ptp(mesh.nodes, axis=0).max():.1e}")
        assert change < RIGID_TOL * np.ptp(mesh.nodes, axis=0).max()


def test_the_pattern_does_not_depend_on_what_is_closed():
    contacts, few = pressed(True, False, 3)
    _, many = pressed(True, False, 40)
    a, b = contacts.evaluate(few, tangent=True).matrix, contacts.evaluate(many, tangent=True).matrix
    none = contacts.evaluate(np.where(np.arange(few.size) % 3 == 2, 1e-3, 0.0) * np.repeat(np.isin(np.arange(few.size // 3),
                             tc.body_nodes(contacts.mesh, 2)), 3), tangent=True).matrix
    for other in (b, none):
        assert np.array_equal(a.indptr, other.indptr) and np.array_equal(a.indices, other.indices)
    assert not none.data.any()
