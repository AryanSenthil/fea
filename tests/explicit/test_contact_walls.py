"""Rigid walls of the contact module against closed forms, on free lumped masses (no elements, CPU device)."""

import math

import numpy as np
import pytest
from test_contact_support import Particles, face_nodes

from fea.core.errors import InputError
from fea.core.testing import box_mesh
from fea.explicit.contact import DEFAULT_PENALTY, ContactOptions, RigidWall, build_contact
from fea.verify.analytic import sliding_block

SIDE = 0.02
FLOOR = RigidWall(point=(0.0, 0.0, 0.0), normal=(0.0, 0.0, 1.0), name="floor")
#: Gravity of the friction tests [m/s^2]: strong, so that a stop takes hundreds of steps and not a million.
GRAVITY = 2.0e4
BOTTOM = 5  # CAD face z0 of a box


def block(gap=1.0e-4, divisions=(2, 2, 2)):
    return box_mesh((SIDE, SIDE, SIDE), divisions, origin=(0.0, 0.0, gap))


def hold_all_but(mesh, nodes) -> np.ndarray:
    held = np.full(mesh.n_nodes, 7, np.int32)
    held[nodes] = 0
    return held


def node_stiffness(p: Particles, penalty=DEFAULT_PENALTY) -> np.ndarray:
    """The wall penalty stiffness of every node: penalty * m * (2 / stable step)^2, N/m."""
    return penalty * p.mass * (2.0 / p.stable_dt) ** 2


# ------------------------------------------------------------------------------------------- force and energy
@pytest.mark.parametrize("dtype, tol", [("float64", 1e-9), ("float32", 2e-5)])
def test_the_wall_force_is_stiffness_times_depth_along_the_normal(dtype, tol):
    mesh = block(gap=-3.0e-6)  # the bottom face starts 3 micrometres behind the wall
    p = Particles(mesh, walls=[FLOOR], options=ContactOptions(initial_penetration="allow"), dtype=dtype)
    bottom = face_nodes(mesh, BOTTOM)
    k = node_stiffness(p)
    expected = np.zeros((mesh.n_nodes, 3))
    expected[bottom, 2] = k[bottom] * 3.0e-6
    np.testing.assert_allclose(p.forces(), expected, rtol=tol, atol=tol * expected.max())
    seen = p.contact.record()
    assert seen["active"] == len(bottom) and seen["released"] == 0 and seen["missed"] == 0
    assert seen["max_penetration"] == pytest.approx(3.0e-6, rel=tol)
    np.testing.assert_allclose(seen["wall_force"], [[0.0, 0.0, expected[:, 2].sum()]], rtol=tol, atol=tol * expected.max())
    assert seen["penalty"] == pytest.approx(0.5 * (k[bottom] * 3.0e-6**2).sum(), rel=tol)
    # every node on the wall adds the same share of the element frequency: the penalty
    assert seen["frequency_ratio"] == pytest.approx(DEFAULT_PENALTY, rel=1e-3)


def test_a_bounce_returns_the_speed_and_the_work_is_accounted_for():
    mesh = block()
    p = Particles(mesh, walls=[FLOOR], velocity=(0.0, 0.0, -2.0))
    dt = 0.9 * p.contact.limit_dt(p.stable_dt)
    start = p.leapfrog_kinetic(dt)
    p.run(dt, 600)
    seen = p.contact.record()
    surface = np.unique(mesh.tris)
    inside = np.setdiff1d(np.arange(mesh.n_nodes), surface)
    v = p.velocities()
    # penalty contact entered between two steps returns the speed to within (omega_c dt)^2 / 4 of the energy
    omega_c_dt = 2.0 * math.sqrt(DEFAULT_PENALTY) * dt / p.stable_dt
    worst = 0.25 * omega_c_dt**2
    assert 0.02 < worst < 0.05
    assert np.all(np.abs(v[surface, 2] ** 2 / 4.0 - 1.0) < worst)
    np.testing.assert_allclose(v[inside], [[0.0, 0.0, -2.0]] * len(inside))  # not on the surface: never touched
    assert np.abs(v[:, :2]).max() == 0.0
    # the kinetic energy (leapfrog form) changes by exactly the work of the contact forces
    assert p.leapfrog_kinetic(dt) - start == pytest.approx(seen["nodal_work"], rel=1e-9)
    # nothing is stored, dissipated or put in by the wall at the end: the work is all "energy error", and small
    assert seen["penalty"] == 0.0 and seen["friction"] == 0.0 and seen["wall_work"] == 0.0
    assert seen["energy_error"] == pytest.approx(seen["nodal_work"], rel=1e-9)
    assert abs(seen["energy_error"]) < 2e-3 * start


def test_a_frictionless_wall_at_an_angle_reflects_the_velocity():
    mesh = block()
    n = np.array([1.0, 0.0, 2.0]) / math.sqrt(5.0)
    wall = RigidWall(point=(0.0, 0.0, -1.0e-4), normal=tuple(2.0 * n))  # the normal need not have unit length
    v0 = np.array([-100.0, 50.0, -300.0])  # fast, so that the far side of the block arrives within a few hundred steps
    p = Particles(mesh, walls=[wall], velocity=v0)
    dt = 0.9 * p.contact.limit_dt(p.stable_dt)
    p.run(dt, 500)
    surface = np.unique(mesh.tris)
    x, v = p.positions(), p.velocities()
    assert np.all((x[surface] - np.array(wall.point)) @ n > 0.0)  # all have come back out
    mirrored = v0 - 2.0 * (v0 @ n) * n
    np.testing.assert_allclose(v[surface] - np.outer(v[surface] @ n, n), np.tile(mirrored - (mirrored @ n) * n, (len(surface), 1)), atol=1e-12)
    np.testing.assert_allclose(v[surface] @ n, mirrored @ n, rtol=0.02)


def test_a_moving_wall_does_work_on_what_it_hits():
    mesh = block(gap=1.0e-5)
    speed = 1.5
    wall = RigidWall(point=(0.0, 0.0, 0.0), normal=(0.0, 0.0, 1.0), velocity=(0.0, 0.0, speed), faces=[BOTTOM])
    p = Particles(mesh, walls=[wall])
    dt = 0.9 * p.contact.limit_dt(p.stable_dt)
    p.run(dt, 500)
    bottom = face_nodes(mesh, BOTTOM)
    v = p.velocities()
    # elastic impact with a wall of unlimited mass: the nodes leave at twice its speed
    np.testing.assert_allclose(v[bottom, 2], 2.0 * speed, rtol=0.02)
    assert np.abs(np.delete(v, bottom, axis=0)).max() == 0.0
    seen = p.contact.record()
    assert seen["wall_work"] == pytest.approx(p.kinetic(), rel=0.02)
    assert seen["nodal_work"] == pytest.approx(p.kinetic(), rel=1e-3)
    assert seen["energy_error"] == pytest.approx(seen["nodal_work"] - seen["wall_work"], rel=1e-9)


# ------------------------------------------------------------------------------------------------- friction
def sliding(mu, angle=0.0, speed=0.0, friction_stiffness=1.0):
    """The bottom nodes of a block resting on the floor at their equilibrium depth; gravity turned by ``angle``."""
    mesh = block(gap=0.0)
    bottom = face_nodes(mesh, BOTTOM)
    stable = Particles(mesh).stable_dt
    depth = GRAVITY * math.cos(angle) / (DEFAULT_PENALTY * (2.0 / stable) ** 2)  # the same for every node: k is tied to the mass
    u0 = np.zeros((mesh.n_nodes, 3))
    u0[bottom, 2] = -depth
    v0 = np.zeros((mesh.n_nodes, 3))
    v0[bottom, 0] = speed
    wall = RigidWall(point=(0.0, 0.0, 0.0), normal=(0.0, 0.0, 1.0), friction=mu, faces=[BOTTOM])
    p = Particles(mesh, walls=[wall], velocity=v0, displacement=u0, held=hold_all_but(mesh, bottom),
                  gravity=(GRAVITY * math.sin(angle), 0.0, -GRAVITY * math.cos(angle)),
                  options=ContactOptions(initial_penetration="allow", friction_stiffness=friction_stiffness))
    return p, bottom, depth


def test_a_sliding_block_stops_where_coulomb_says():
    mu, speed = 0.3, 1.0
    ref = sliding_block(speed, mu, gravity=GRAVITY)
    p, bottom, depth = sliding(mu, speed=speed)
    dt = 0.9 * p.contact.limit_dt(p.stable_dt)
    start = p.kinetic()
    # half way to the stop: the closed-form speed and position
    half = int(0.5 * ref["stopping_time"] / dt)
    p.run(dt, half)
    # friction has no force before there is slip, so the start value of the acceleration is without it: half a step late
    late = 0.5 * mu * GRAVITY * dt
    assert late < 2e-3 * speed
    np.testing.assert_allclose(p.velocities()[bottom, 0], ref["velocity"](p.time) + late, rtol=1e-6)
    np.testing.assert_allclose(p.u.numpy()[bottom, 0], ref["position"](p.time) + late * p.time, rtol=1e-6)
    p.run(dt, int(1.5 * ref["stopping_time"] / dt))
    travelled = p.u.numpy()[bottom, 0]
    np.testing.assert_allclose(travelled, ref["stopping_distance"], rtol=5e-3)
    # the stop is a stick spring without damping: what is left rings at mu g / omega_t, a small part of the speed
    omega_t = 2.0 * math.sqrt(DEFAULT_PENALTY) / p.stable_dt
    assert 0.0 < mu * GRAVITY / omega_t < 0.01 * speed
    assert np.abs(p.velocities()[bottom, 0]).max() <= 1.05 * mu * GRAVITY / omega_t
    seen = p.contact.record()
    assert seen["friction"] == pytest.approx(start, rel=5e-3)  # the kinetic energy went into friction
    assert abs(seen["energy_error"]) < 2e-3 * start
    assert seen["max_penetration"] == pytest.approx(depth, rel=1e-3)


@pytest.mark.parametrize("friction_stiffness", [1.0, 0.25])
def test_below_the_friction_angle_it_holds_and_above_it_slides(friction_stiffness):
    mu = 0.4
    for part, slides in ((0.45, False), (0.9, False), (1.3, True)):
        angle = part * math.atan(mu)
        ref = sliding_block(0.0, mu, slope_angle=angle, gravity=GRAVITY)
        assert bool(ref["holds"]) != slides
        p, bottom, depth = sliding(mu, angle=angle, friction_stiffness=friction_stiffness)
        dt = 0.9 * p.contact.limit_dt(p.stable_dt)
        p.run(dt, 3000)
        moved = p.u.numpy()[bottom, 0]
        # the stick spring stretches by (tangential force / stick stiffness) before friction is at its full value
        stretch = mu * depth / friction_stiffness
        assert stretch < 2e-6 * SIDE
        if slides:
            # once it slides, the acceleration is the closed form; the start (the stick spring stretches first) leaves it a little
            # ahead. Measured: the speed 0.10 % and 0.21 % above the closed form with the two stick stiffnesses, the way 0.21 % and
            # 0.41 %
            t1, v1 = p.time, p.velocities()[bottom, 0]
            p.run(dt, 3000)
            np.testing.assert_allclose((p.velocities()[bottom, 0] - v1) / (p.time - t1), ref["acceleration"], rtol=1e-6)
            np.testing.assert_allclose(p.velocities()[bottom, 0], ref["velocity"](p.time), rtol=5e-3)
            np.testing.assert_allclose(p.u.numpy()[bottom, 0], ref["position"](p.time), rtol=5e-3)
            assert np.all(p.velocities()[bottom, 0] > ref["velocity"](p.time))  # late friction: a little too fast, never too slow
            continue
        # Held by the stick spring, which has no damping: let go from rest it swings to twice its rest stretch.
        rest = math.tan(angle) / mu * stretch
        p.run(dt, 3000)
        later = p.u.numpy()[bottom, 0]
        assert np.abs(later - moved).max() < 2.0 * stretch  # it rings about one place: no creep
        if part < 0.5:
            # the swing stays below the Coulomb limit: no slip at all, and nothing dissipated
            assert moved.min() >= 0.0 and max(moved.max(), later.max()) <= 2.0 * rest * (1.0 + 1e-6)
            assert p.contact.record()["friction"] < 1e-9 * p.mass[bottom].sum() * GRAVITY * stretch
        else:
            # the swing passes the limit once and the block slips (2 tan / mu - 1) / (2 (1 - tan / mu)) stretches, then holds
            ratio = math.tan(angle) / mu
            slip = (2.0 * ratio - 1.0) / (2.0 * (1.0 - ratio)) * stretch
            assert slip > 3.0 * stretch
            assert max(moved.max(), later.max()) < stretch + slip
            assert p.contact.record()["friction"] > 0.0


def test_a_wall_that_slides_under_a_resting_block_drags_it_along():
    mu, speed = 0.3, 0.8
    mesh = block(gap=0.0)
    bottom = face_nodes(mesh, BOTTOM)
    wall = RigidWall(point=(0.0, 0.0, 0.0), normal=(0.0, 0.0, 1.0), velocity=(speed, 0.0, 0.0), friction=mu, faces=[BOTTOM])
    p = Particles(mesh, walls=[wall], held=hold_all_but(mesh, bottom), gravity=(0.0, 0.0, -GRAVITY))
    dt = 0.9 * p.contact.limit_dt(p.stable_dt)
    p.run(dt, int(3.0 * speed / (mu * GRAVITY) / dt))
    v = p.velocities()[bottom]
    # the nodes bounce on the wall (they start at depth 0, not at rest on it), so only the mean drag is closed form
    np.testing.assert_allclose(v[:, 0], speed, rtol=0.02)
    seen = p.contact.record()
    gained = 0.5 * float(p.mass[bottom].sum()) * speed**2
    # dragging a mass up to the speed of a belt dissipates as much as the mass gains: the belt does twice that
    assert seen["friction"] == pytest.approx(gained, rel=0.03)
    assert seen["wall_work"] == pytest.approx(2.0 * gained, rel=0.03)
    assert abs(seen["energy_error"]) < 0.02 * gained


# ---------------------------------------------------------------------------------------------- the step limit
def test_the_reported_step_limit_is_the_stability_limit_of_a_node_on_a_wall():
    mesh = block(gap=0.0)
    bottom = face_nodes(mesh, BOTTOM)
    grown = {}
    for factor in (0.98, 1.02):
        stable = Particles(mesh).stable_dt
        depth = GRAVITY / (DEFAULT_PENALTY * (2.0 / stable) ** 2)
        u0 = np.zeros((mesh.n_nodes, 3))
        u0[bottom, 2] = -depth
        v0 = np.zeros((mesh.n_nodes, 3))
        v0[bottom, 2] = 1.0e-9  # a small push about the rest position: the node stays on the wall
        p = Particles(mesh, walls=[RigidWall((0.0, 0.0, 0.0), (0.0, 0.0, 1.0), faces=[BOTTOM])], velocity=v0, displacement=u0,
                      held=hold_all_but(mesh, bottom), gravity=(0.0, 0.0, -GRAVITY), options=ContactOptions(initial_penetration="allow"))
        limit = p.contact.limit_dt(math.inf)  # no elements: the contact alone sets the step
        assert limit == pytest.approx(stable / math.sqrt(DEFAULT_PENALTY), rel=1e-12)
        p.run(factor * limit, 400)
        assert p.bound == pytest.approx(limit, rel=1e-4)  # what the device left in scal[2] is the same number
        grown[factor] = np.abs(p.velocities()[bottom, 2]).max() / 1.0e-9
    assert grown[0.98] < 20.0  # bounded (beats near the limit)
    assert grown[1.02] > 1.0e6  # unstable


def test_the_step_bound_combines_the_elements_and_the_contact_on_the_device():
    mesh = block(gap=-1.0e-6)
    options = ContactOptions(initial_penetration="allow", penalty=0.2)
    stable = Particles(mesh).stable_dt
    p = Particles(mesh, walls=[FLOOR], options=options, element_bound=stable)
    assert p.contact.frequency_floor == 0.2
    assert p.contact.limit_dt(stable) == pytest.approx(stable / math.sqrt(1.2), rel=1e-12)
    p.run(0.5 * stable, 1)
    assert p.bound == pytest.approx(stable / math.sqrt(1.2), rel=2e-5)
    assert p.contact.report.step_factor_floor == pytest.approx(1.0 / math.sqrt(1.2))
    # a floor above what is in contact keeps the bound where the solver planned it
    q = Particles(mesh, walls=[FLOOR], options=ContactOptions(initial_penetration="allow", penalty=0.2, frequency_floor=0.5), element_bound=stable)
    q.run(0.5 * stable, 1)
    assert q.bound == pytest.approx(stable / math.sqrt(1.5), rel=2e-5)
    # the damped step of the solver (bulk viscosity) scales the contact share the same way
    damped = build_contact(mesh, {1: p_material()}, walls=[FLOOR], options=options, device="cpu", dtype="float64", step_factor=0.9)
    assert damped.limit_dt(stable) == pytest.approx(1.0 / math.sqrt(1.0 / stable**2 + 0.2 / (0.81 * stable**2)), rel=1e-12)


def p_material():
    from test_contact_support import steel

    return steel()


# ---------------------------------------------------------------------------------------- start penetrations
def test_nodes_that_start_behind_a_wall_are_refused_with_place_and_depth():
    mesh = block(gap=-2.5e-4)
    with pytest.raises(InputError) as caught:
        Particles(mesh, walls=[FLOOR])
    err = caught.value
    assert err.code == "initial_penetration" and "offset" in err.hint
    bottom = face_nodes(mesh, BOTTOM)
    assert err.details["count"] == len(bottom)
    assert err.details["max_depth"] == pytest.approx(2.5e-4, rel=1e-9)
    worst = err.details["worst"][0]
    assert worst["node"] == bottom.min() and worst["against"] == "floor" and worst["depth"] == pytest.approx(2.5e-4, rel=1e-9)
    np.testing.assert_allclose(worst["position"], mesh.nodes[worst["node"]])
    assert "floor" in str(err) and "2.500e-04" in str(err)


def test_touching_a_wall_is_not_a_start_penetration():
    mesh = block(gap=0.0)
    p = Particles(mesh, walls=[FLOOR])
    assert p.contact.report.initial_penetration_count == 0 and not p.contact.report.notes
    # nor is a depth below the tolerance (a fraction of the local facet size)
    mesh = block(gap=-1.0e-9)
    assert Particles(mesh, walls=[FLOOR]).contact.report.initial_penetration_count == 0
    with pytest.raises(InputError):
        Particles(mesh, walls=[FLOOR], options=ContactOptions(initial_penetration_tolerance=0.0))


def test_offset_starts_without_force_and_the_offset_shrinks_as_the_node_backs_out():
    depth = 2.5e-4
    mesh = block(gap=-depth)
    bottom = face_nodes(mesh, BOTTOM)
    p = Particles(mesh, walls=[FLOOR], options=ContactOptions(initial_penetration="offset"), held=np.full(mesh.n_nodes, 7, np.int32))
    report = p.contact.report
    assert report.initial_penetration_count == len(bottom) and report.initial_penetration_max == pytest.approx(depth)
    assert "offset" in report.notes[0]
    assert np.abs(p.forces()).max() == 0.0
    k = node_stiffness(p)[bottom]

    def push(dz):
        """Move the (held) block by dz and evaluate the contact there."""
        u = p.u.numpy()
        u[:, 2] += dz
        p.u.assign(u)
        p.run(1.0e-9, 1)
        return p.forces()[bottom, 2]

    np.testing.assert_allclose(push(-1.0e-5), k * 1.0e-5, rtol=1e-6)  # deeper than at the start: only the extra depth counts
    np.testing.assert_allclose(push(+1.0e-5), 0.0, atol=1e-6 * k.max() * 1.0e-5)
    assert np.abs(push(+1.0e-4)).max() == 0.0  # backing out: no force, and the offset follows
    np.testing.assert_allclose(push(-4.0e-5), k * 4.0e-5, rtol=1e-6)  # it does not come back
    assert np.abs(push(+3.0e-4)).max() == 0.0  # out of the wall altogether
    np.testing.assert_allclose(push(-2.0e-4), k * 9.0e-5, rtol=1e-6)  # once it has been out, the wall acts in full


def test_allow_starts_under_force_and_says_so():
    mesh = block(gap=-2.5e-4)
    p = Particles(mesh, walls=[FLOOR], options=ContactOptions(initial_penetration="allow"))
    bottom = face_nodes(mesh, BOTTOM)
    np.testing.assert_allclose(p.forces()[bottom, 2], node_stiffness(p)[bottom] * 2.5e-4, rtol=1e-9)
    assert "under force" in p.contact.report.notes[0]
    assert p.contact.record()["penalty"] > 0.0


# ------------------------------------------------------------------------------------------------ many nodes
def test_thousands_of_nodes_on_a_wall_at_once():
    mesh = box_mesh((0.4, 0.4, 0.01), (40, 40, 1), origin=(0.0, 0.0, -1.0e-6))
    bottom = face_nodes(mesh, BOTTOM)
    assert len(bottom) == 81 * 81
    runs = []
    for _ in range(2):
        p = Particles(mesh, walls=[RigidWall((0.0, 0.0, 0.0), (0.0, 0.0, 1.0), friction=0.2)], velocity=(0.3, -0.2, -1.0),
                      options=ContactOptions(initial_penetration="allow"))
        k = node_stiffness(p)
        assert p.contact.record()["wall_force"][0, 2] == pytest.approx((k[bottom] * 1.0e-6).sum(), rel=1e-9)
        dt = 0.9 * p.contact.limit_dt(p.stable_dt)
        p.run(dt, 60)
        runs.append((p.forces(), p.velocities(), p.contact.record()))
    seen = runs[0][2]
    assert seen["missed"] == 0 and seen["released"] == 0
    assert np.all(runs[0][1][bottom, 2] > 0.9)  # all have bounced
    assert np.all(runs[0][1][bottom, 0] < 0.3)  # and were slowed by friction while they did
    assert seen["friction"] > 0.0
    # a second run gives the same bits
    assert np.array_equal(runs[0][0], runs[1][0]) and np.array_equal(runs[0][1], runs[1][1])
    assert runs[0][2]["friction"] == runs[1][2]["friction"]


# -------------------------------------------------------------------------------------------------- input
def test_bad_walls_and_options_are_refused():
    mesh = block()
    mat = {1: p_material()}

    def build(**kw):
        return build_contact(mesh, mat, device="cpu", dtype="float64", **kw)

    with pytest.raises(InputError, match="normal"):
        build(walls=[RigidWall((0, 0, 0), (0, 0, 0))])
    with pytest.raises(InputError, match="friction"):
        build(walls=[RigidWall((0, 0, 0), (0, 0, 1), friction=-0.1)])
    with pytest.raises(InputError, match="penalty"):
        build(walls=[RigidWall((0, 0, 0), (0, 0, 1), penalty=0.0)])
    with pytest.raises(InputError):
        build(walls=[RigidWall((0, 0, 0), (0, 0, 1), faces=[99])])
    with pytest.raises(InputError, match="three"):
        build(walls=[RigidWall((0, 0), (0, 0, 1))])
    for bad in (dict(penalty=0.0), dict(friction_stiffness=0.0), dict(max_penetration=0.0), dict(initial_penetration="ignore"),
                dict(search_margin=0.0), dict(max_candidates=0), dict(frequency_floor=-1.0)):
        with pytest.raises(InputError):
            build(walls=[FLOOR], options=ContactOptions(**bad))
    with pytest.raises(InputError, match="dtype"):
        build_contact(mesh, mat, walls=[FLOOR], device="cpu", dtype="float16")
    # nothing to do is not an error: the object then costs nothing per step
    empty = build()
    assert empty.report.n_contact_nodes == 0 and empty.record()["active"] == 0
