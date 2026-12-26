"""The force and the stiffness of friction by themselves: differences, balance, rigid motion, and that a trial leaves nothing behind."""

from __future__ import annotations

import contact_cases as cc
import numpy as np
import pytest
import tie_nl_cases as tc
from nonlinear_helpers import rotation_matrix

#: Stiffness against central differences of the force, force and torque in total over the sum of the nodal forces, and the change of the
#: shear under a rigid motion of both bodies over its size.
DIFFERENCE_TOL, BALANCE_TOL, RIGID_TOL = 1.0e-6, 1.0e-13, 1.0e-8
TURN = rotation_matrix((1.0, 2.0, 0.5), 0.6)
STEP = 3.0e-11  # m
CASES = ("stick", "slip", "closing")


def pressed(case: str, finite: bool, turned: bool, following: str):
    """A set, the state at the start of an increment and a trial displacement in it.

    The upper block is pushed in unevenly and aside obliquely, and every node is moved a little at random. "stick": all points hold; "slip":
    a part of them slides; "closing": the blocks start apart and touch in this increment. With large deformation both bodies are
    turned by 0.7 rad and stretched by 3 percent on top."""
    mesh = tc.two_blocks(gap=2e-7 if case == "closing" else 0.0)
    turn = TURN if turned else np.eye(3)
    mesh = tc.moved(mesh, turn) if turned else mesh
    spec = cc.guided(contacts=[cc.rubbing()])
    contacts = cc.contact_set(mesh, spec, finite=finite, following=following)
    upper, random = tc.body_nodes(mesh, 2), np.random.default_rng(1)
    local = (mesh.nodes[upper] - mesh.nodes[upper].mean(axis=0)) @ turn / tc.HEIGHT

    def moved(down: float, aside: float) -> np.ndarray:
        u, one = np.zeros((mesh.n_nodes, 3)), np.ones(len(upper))
        u[upper] = np.stack([aside * one, 0.4 * aside * one, -down * (1.0 + 0.5 * local[:, 0] + 0.2 * local[:, 1])], axis=1) @ turn.T
        return (u + 1e-9 * random.uniform(-1.0, 1.0, u.shape)).ravel()

    state = contacts.first_state(np.zeros(mesh.n_dof))
    if case != "closing":
        state = contacts.advance(moved(4e-7, 1e-8 if case == "stick" else 3e-8), state)
    u = moved(5e-7, {"stick": 2e-8, "slip": 1.6e-7, "closing": 1.9e-7}[case])
    if finite:
        u = ((mesh.nodes + u.reshape(-1, 3)) @ (1.03 * rotation_matrix((3.0, 1.0, 2.0), 0.7)).T - mesh.nodes).ravel()
    return contacts, state, u


@pytest.mark.parametrize("case", CASES)
@pytest.mark.parametrize("following", ["a", "b"])
@pytest.mark.parametrize("turned", [False, True], ids=["flat", "tilted"])
@pytest.mark.parametrize("finite", [False, True], ids=["small", "large"])
def test_the_stiffness_is_the_derivative_of_the_force(finite, turned, following, case):
    contacts, state, u = pressed(case, finite, turned, following)
    at = contacts.evaluate(u, tangent=True, state=state)
    sliding, closed = int(at.sliding.sum()), at.n_closed
    if case == "stick":
        assert closed > 0 and sliding == 0
    elif case == "slip":
        assert 0 < sliding < closed
    else:
        assert (state.gap[at.closed] > 0.0).all() and closed > 0 and sliding > 0
    move = np.random.default_rng(2).uniform(-1.0, 1.0, u.size)
    plus, minus = (contacts.evaluate(u + sign * STEP * move, tangent=False, state=state) for sign in (1.0, -1.0))
    for other in (plus, minus):  # across a change of state the slope jumps, and the difference would mean nothing
        assert np.array_equal(other.closed, at.closed) and np.array_equal(other.sliding, at.sliding)
    slope, product = (plus.force - minus.force) / (2.0 * STEP), at.times(move)
    error = np.linalg.norm(slope - product) / np.linalg.norm(product)
    k = at.matrix
    skew = abs(k - k.T).max() / abs(k).max()
    print(f"\nclosed {closed}, sliding {sliding}, difference {error:.1e}, asymmetry {skew:.2f}")
    assert error < DIFFERENCE_TOL
    assert np.allclose(k @ move, product, rtol=1e-12, atol=1e-12 * np.abs(product).max())
    if sliding:
        assert skew > 1e-3  # the limit follows the pressure: a symmetric matrix would have lost that term


@pytest.mark.parametrize("case", CASES)
@pytest.mark.parametrize("finite", [False, True], ids=["small", "large"])
def test_the_forces_balance(finite, case):
    contacts, state, u = pressed(case, finite, True, "b")
    force = contacts.evaluate(u, tangent=False, state=state).force.reshape(-1, 3)
    size = np.linalg.norm(force, axis=1).sum()
    total = np.linalg.norm(force.sum(axis=0)) / size
    print(f"\nforce {total:.1e}")
    assert total < BALANCE_TOL
    if finite:  # with small deformation a gap leaves its moment: test_friction_patch.py
        at = contacts.mesh.nodes + u.reshape(-1, 3)
        torque = np.linalg.norm(np.cross(at - at.mean(axis=0), force).sum(axis=0)) / size / np.linalg.norm(np.ptp(at, axis=0))
        print(f"torque {torque:.1e}")
        assert torque < BALANCE_TOL


@pytest.mark.parametrize("following", ["a", "b"])
def test_a_rigid_turn_of_both_bodies_turns_the_shear_with_them(following):
    mesh = tc.two_blocks()
    contacts = cc.contact_set(mesh, cc.guided(contacts=[cc.rubbing()]), finite=True, following=following)
    u = np.zeros((mesh.n_nodes, 3))
    u[tc.body_nodes(mesh, 2)] = [3e-8, 1e-8, -4e-7]
    state = contacts.advance(u.ravel(), contacts.first_state(np.zeros(mesh.n_dof)))
    turn = rotation_matrix((3.0, 1.0, 2.0), 1.3)
    turned = ((mesh.nodes + u) @ turn.T + [0.02, -0.01, 0.03] - mesh.nodes).ravel()
    after = contacts.advance(turned, state)
    change = np.abs(after.elastic - state.elastic).max() / np.abs(state.elastic).max()
    force, was = (contacts.evaluate(v, tangent=False, state=s).force.reshape(-1, 3) for v, s in ((turned, state), (u.ravel(), state)))
    print(f"\nchange of the shear {change:.1e}, of the nodal forces {np.abs(force - was @ turn.T).max() / np.abs(was).max():.1e}")
    assert np.abs(state.elastic).max() > 1e-8 and change < RIGID_TOL
    assert np.abs(force - was @ turn.T).max() < RIGID_TOL * np.abs(was).max()


@pytest.mark.parametrize("finite", [False, True], ids=["small", "large"])
def test_a_trial_changes_nothing(finite):
    """The state is read and never written, and the same arguments give the same force, whatever was evaluated in between."""
    contacts, state, u = pressed("slip", finite, False, "b")
    kept = [np.array(part) for part in (state.elastic, state.slip, state.gap, state.sliding)]
    first = contacts.evaluate(u, tangent=True, state=state)
    contacts.evaluate(1.7 * u, tangent=True, closing=True, state=state)
    contacts.advance(0.3 * u, state)
    again = contacts.evaluate(u, tangent=True, state=state)
    assert np.array_equal(first.force, again.force) and np.array_equal(first.blocks, again.blocks)
    assert all(np.array_equal(a, b) for a, b in zip(kept, (state.elastic, state.slip, state.gap, state.sliding), strict=True))


@pytest.mark.parametrize("finite", [False, True], ids=["small", "large"])
@pytest.mark.parametrize("following", ["a", "b"])
@pytest.mark.parametrize("aside", [3e-8, 4e-7])
def test_only_the_movement_after_the_touch_counts(aside, following, finite):
    """The upper block goes down through a gap and aside along a straight way, as a rigid body: every point does the same, by hand.

    The touch comes after the share ``gap / down`` of the way, so the joint slides by the rest of it. Two increments that end where the one
    does give the same shear, though the touch is in the first of them."""
    gap, down = 2e-7, 5e-7
    mesh = tc.two_blocks(gap=gap)
    contacts = cc.contact_set(mesh, cc.guided(contacts=[cc.rubbing()]), finite=finite, following=following, stick_ratio=0.5)
    plan = contacts.plans[0]

    def moved(share: float) -> np.ndarray:
        u = np.zeros((mesh.n_nodes, 3))
        u[tc.body_nodes(mesh, 2)] = share * np.array([0.6 * aside, 0.8 * aside, -down])
        return u.ravel()

    start = contacts.first_state(np.zeros(mesh.n_dof))
    once, half = contacts.advance(moved(1.0), start), contacts.advance(moved(0.8), start)
    twice = contacts.advance(moved(1.0), half)
    grip, most = plan.stick_stiffness * aside * (1.0 - gap / down), cc.MU * plan.stiffness * (down - gap)
    assert (grip > most) == (aside > 1e-7)  # one case sticks and one slides
    force = cc.body_force(contacts, moved(1.0), start, 2)
    want = min(grip, most) * tc.SIDE**2
    print(f"\nshear {np.linalg.norm(force[:2]):.10g} N, by hand {want:.10g} N")
    assert np.allclose(force, [-0.6 * want, -0.8 * want, plan.stiffness * (down - gap) * tc.SIDE**2], rtol=1e-8, atol=1e-8 * want)
    for state in (once, twice):
        assert np.allclose(np.linalg.norm(cc.point_shear(contacts, state), axis=1), min(grip, most), rtol=1e-8)
        assert state.sliding.all() == (grip > most) and state.sliding.any() == (grip > most)


def test_the_first_state_shortens_what_lies_beyond_the_limit():
    """A stored elastic slip that was rounded up must not let its point go on as sliding when the movement turns round."""
    contacts, state, u = pressed("slip", False, False, "b")
    state = contacts.advance(u, state)
    rounded = contacts.first_state(u, state.elastic * (1.0 + 1e-6))
    limit = cc.MU * contacts.pressure(contacts.gap(u))
    size = np.linalg.norm(cc.point_shear(contacts, rounded), axis=1)
    assert (size <= limit * (1.0 + 1e-12)).all() and np.allclose(size[state.sliding], limit[state.sliding], rtol=1e-12)
    held = np.linalg.norm(rounded.elastic, axis=1) > 0.0
    assert held.any() and not rounded.elastic[contacts.gap(u) >= 0.0].any()
    assert not contacts.evaluate(u, tangent=False, state=rounded).sliding.any()  # nothing moves yet: all on or under the limit, all sticking
