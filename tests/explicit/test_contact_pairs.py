"""Contact between bodies and of a surface with itself: forces, momentum, friction, start penetrations and the
limits of the method, on free lumped masses (no elements, CPU device)."""

import math

import numpy as np
import pytest
from test_contact_support import (
    Particles,
    body_nodes,
    face_nodes,
    merge,
    momentum,
    placed,
    rotation,
    steel,
    two_boxes,
)

from fea.core.errors import InputError
from fea.core.testing import box_mesh
from fea.explicit.contact import (
    DEFAULT_MAX_PENETRATION,
    DEFAULT_PENALTY,
    ContactOptions,
    SurfacePair,
    build_contact,
)
from fea.explicit.contact_surface import SUB_TRIANGLES, exterior_faces

SIDE = 0.02
A_BOTTOM, B_TOP = 5, 12  # CAD faces: z0 of the first box, z1 of the second
ALLOW = ContactOptions(initial_penetration="allow")
GRAVITY = 2.0e4  # m/s^2, strong so that a stop takes hundreds of steps


def stacked(overlap=0.0, shift=(0.0031, 0.0047), div_a=(2, 2, 2), div_b=(3, 3, 2), size_b=1.6 * SIDE):
    """A small box on a larger one, moved sideways so that no nodes line up; ``overlap`` is how far it starts inside."""
    return two_boxes((SIDE, SIDE, SIDE), div_a, (shift[0], shift[1], SIDE - overlap), (size_b, size_b, SIDE), div_b, (0.0, 0.0, 0.0))


def flat_forces(p: Particles, slaves, master_face, depth, sign, penalty=DEFAULT_PENALTY) -> np.ndarray:
    """Node-to-facet penalty forces of ``slaves`` on a flat face z = const they are ``depth`` behind, in plain numpy:
    stiffness penalty * omega^2 / (1 / m_node + sum of share / m), force along z, reaction in the shares of the facet."""
    mesh, mass = p.mesh, p.mass
    x = p.positions()
    omega2 = (2.0 / p.stable_dt) ** 2
    facets = mesh.tris[mesh.tri_face == master_face][:, SUB_TRIANGLES].reshape(-1, 3)
    corner = x[facets][:, :, :2]
    edges = np.stack([corner[:, 1] - corner[:, 0], corner[:, 2] - corner[:, 0]], axis=2)
    out = np.zeros((mesh.n_nodes, 3))
    for s in slaves:
        vw = np.linalg.solve(edges, (x[s, :2] - corner[:, 0])[:, :, None])[:, :, 0]
        share = np.column_stack([1.0 - vw.sum(axis=1), vw])
        inside = np.flatnonzero((share >= -1e-9).all(axis=1))
        if inside.size == 0:
            continue  # beside the other face: not in contact
        j = inside[0]
        k = penalty * omega2 / (1.0 / mass[s] + (share[j] / mass[facets[j]]).sum())
        out[s, 2] += sign * k * depth
        np.add.at(out[:, 2], facets[j], -sign * k * depth * share[j])
    return out


# ------------------------------------------------------------------------------------------------- forces
@pytest.mark.parametrize("two_pass", [True, False])
def test_flat_contact_forces_match_an_independent_evaluation(two_pass):
    depth = 2.0e-5
    mesh = stacked(overlap=depth)
    p = Particles(mesh, pairs=[SurfacePair([A_BOTTOM], [B_TOP], two_pass=two_pass)], options=ALLOW)
    expected = flat_forces(p, face_nodes(mesh, A_BOTTOM), B_TOP, depth, +1.0)
    if two_pass:
        expected += flat_forces(p, face_nodes(mesh, B_TOP), A_BOTTOM, depth, -1.0)
    got = p.forces()
    np.testing.assert_allclose(got, expected, rtol=1e-9, atol=1e-9 * np.abs(expected).max())
    # action and reaction: no net force, no net moment
    x = p.positions()
    assert np.abs(got.sum(axis=0)).max() < 1e-12 * np.abs(got).sum()
    assert np.abs(np.cross(x, got).sum(axis=0)).max() < 1e-9 * np.abs(got).sum() * SIDE
    seen = p.contact.record()
    upper = body_nodes(mesh, 1)
    np.testing.assert_allclose(seen["pair_force"][0], got[upper].sum(axis=0), rtol=1e-9, atol=1e-9 * abs(got[upper, 2].sum()))
    assert seen["max_penetration"] == pytest.approx(depth, rel=1e-9)
    assert seen["active"] == (41 if two_pass else 25) and seen["released"] == 0 and seen["missed"] == 0
    # the stored energy is half force times depth, summed over the contacts
    assert seen["penalty"] == pytest.approx(0.5 * depth * got[upper, 2].sum(), rel=1e-9)


def test_the_frequency_the_step_allows_for_bounds_the_true_contact_frequency():
    depth = 2.0e-5
    mesh = stacked(overlap=depth)
    p = Particles(mesh, pairs=[SurfacePair([A_BOTTOM], [B_TOP])], options=ALLOW)
    u0 = p.u.numpy()
    nodes = np.union1d(face_nodes(mesh, A_BOTTOM), face_nodes(mesh, B_TOP))
    step = 1.0e-9
    stiffness = np.zeros((3 * len(nodes), 3 * len(nodes)))
    for j, node in enumerate(nodes):
        for c in range(3):
            up, down = u0.copy(), u0.copy()
            up[node, c] += step
            down[node, c] -= step
            stiffness[:, 3 * j + c] = -(p.evaluate(up)[nodes] - p.evaluate(down)[nodes]).reshape(-1) / (2.0 * step)
    true = np.linalg.eigvals(stiffness / np.repeat(p.mass[nodes], 3)[:, None]).real.max() / (2.0 / p.stable_dt) ** 2
    p.evaluate(u0)
    reported = p.contact.record()["frequency_ratio"]
    # the row-sum bound the device evaluates is above the true value, by less than a factor of two
    assert true < reported < 2.0 * true
    assert reported == pytest.approx(3.1 * DEFAULT_PENALTY, rel=0.02)
    # and the floor the step is planned with from the start is about that
    assert p.contact.frequency_floor == pytest.approx(3.0 * DEFAULT_PENALTY)


@pytest.mark.parametrize("general", [False, True])
def test_faces_that_touch_at_the_start_and_are_pressed_together_give_finite_forces(general):
    # one part resting on another: the first depths are round-off, and the square of 1e-24 m is zero in float32
    mesh = two_boxes((SIDE, SIDE, SIDE), (2, 2, 2), (0.0, 0.0, 0.0), (SIDE, SIDE, SIDE), (2, 2, 2), (0.0, 0.0, -SIDE))
    upper, lower = body_nodes(mesh, 1), body_nodes(mesh, 2)
    mesh.nodes[np.abs(mesh.nodes[:, 2]) < 1e-12, 2] = 0.0  # the common face lies at exactly z = 0
    pair = SurfacePair(exterior_faces(mesh)) if general else SurfacePair([A_BOTTOM], [B_TOP])
    held = np.zeros(mesh.n_nodes, np.int32)
    held[lower] = 7
    p = Particles(mesh, pairs=[pair], dtype="float32", held=held, gravity=(0.0, 0.0, -GRAVITY))
    for depth in 10.0 ** np.arange(-30.0, -13.0):
        u = np.zeros((mesh.n_nodes, 3))
        u[upper, 2] = -depth
        force = p.evaluate(u)
        assert np.isfinite(p.contact.s_f.numpy()).all()  # per contact: in the whole-number sums a NaN is a huge number
        assert np.abs(force).max() <= 4.0 * DEFAULT_PENALTY * p.mass.max() * (2.0 / p.stable_dt) ** 2 * depth
    p.evaluate(np.zeros((mesh.n_nodes, 3)))
    dt = 0.9 * p.contact.limit_dt(p.stable_dt)
    p.run(dt, 40)
    assert np.isfinite(p.velocities()).all() and np.isfinite(p.contact.record()["nodal_work"])
    # The nodes inside the common face are carried: they swing about the resting depth and do not fall. In general contact
    # the nodes on the flush edges are not: they lie on the side faces of the lower box, at distance zero.
    bottom = face_nodes(mesh, A_BOTTOM)
    inner = bottom[(np.abs(mesh.nodes[bottom, :2] - 0.5 * SIDE) < 0.49 * SIDE).all(axis=1)]
    assert len(inner) == 9
    fall = 0.5 * GRAVITY * p.time**2
    assert np.abs(p.u.numpy()[inner, 2]).max() < 0.1 * fall
    assert np.abs(p.u.numpy()[np.setdiff1d(bottom, inner), 2]).max() == pytest.approx(fall, rel=0.05) if general else np.abs(p.u.numpy()[bottom, 2]).max() < 0.1 * fall


# ----------------------------------------------------------------------------------------------- momentum
@pytest.mark.parametrize("mu", [0.0, 0.2])
def test_two_bodies_keep_their_linear_and_angular_momentum(mu):
    # a slightly turned box that arrives at an angle on a box at rest; both are loose lumped masses
    upper = placed(box_mesh((SIDE, SIDE, SIDE), (2, 2, 2)), rotation("x", 0.04) @ rotation("y", 0.03), shift=(0.0041, 0.0063, 0.0))
    upper = placed(upper, shift=(0.0, 0.0, SIDE + 1.0e-5 - upper.nodes[:, 2].min()))
    mesh = merge([upper, box_mesh((1.6 * SIDE, 1.6 * SIDE, SIDE), (3, 3, 2))])
    faces = exterior_faces(mesh)
    assert faces == list(range(1, 13))
    top = body_nodes(mesh, 1)
    v0 = np.zeros((mesh.n_nodes, 3))
    v0[top] = (40.0, -25.0, -90.0)
    p = Particles(mesh, pairs=[SurfacePair(faces[:6], faces[6:], friction=mu)], velocity=v0)
    start, energy = momentum(p.mass, p.positions(), p.velocities()), p.kinetic()
    dt = 0.9 * p.contact.limit_dt(p.stable_dt)
    scale = np.linalg.norm(start[0])
    touched, deepest = 0, 0.0
    for _ in range(80):
        p.run(dt, 1)
        seen = p.contact.record()
        touched, deepest = max(touched, seen["active"]), max(deepest, seen["max_penetration"])
        assert seen["missed"] == 0 and seen["released"] == 0
        now = momentum(p.mass, p.positions(), p.velocities())
        np.testing.assert_allclose(now[0], start[0], rtol=0.0, atol=1e-13 * scale)
        # the running impulse of the pair is what the first body has gained
        gained = (p.mass[top, None] * (p.velocities()[top] - v0[top])).sum(axis=0)
        # (the velocity at a step holds the whole of its last half kick, as the trapezoid sum does)
        np.testing.assert_allclose(seen["pair_impulse"][0], gained, rtol=0.0, atol=1e-12 * scale)
        if mu == 0.0:
            # the force is along the line from the node to the point it presses on: no moment
            np.testing.assert_allclose(now[1], start[1], rtol=0.0, atol=1e-12 * scale * SIDE)
        else:
            # friction acts at the node and reacts on the facet, a penetration depth apart: a small moment is left
            assert np.abs(now[1] - start[1]).max() < mu * deepest * np.abs(seen["pair_impulse"]).max() + 1e-12 * scale * SIDE
    assert touched >= 8 and 5.0e-5 < deepest < 5.0e-4
    assert seen["active"] == 0 and np.linalg.norm(gained) > 0.2  # they have parted, after a real push
    # elastic: the kinetic energy comes back, less what friction took
    assert p.kinetic() == pytest.approx(energy - seen["friction"], rel=1e-3)
    assert seen["friction"] == 0.0 if mu == 0.0 else seen["friction"] > 0.01 * energy
    if mu > 0.0:
        # It slid all the while. Friction starts from nothing at each touch and is at its limit only after a slip of mu times
        # the depth, about one step here, and a loose mass is in contact for less than ten steps: up to 10 % is lost to that.
        assert 0.9 * mu < np.hypot(*seen["pair_impulse"][0, :2]) / seen["pair_impulse"][0, 2] <= mu * (1.0 + 1e-3)


# ------------------------------------------------------------------------------------------- self-contact
def test_one_surface_against_itself_gives_the_forces_of_the_pair():
    depth = 2.0e-5
    mesh = stacked(overlap=depth)
    pair = Particles(mesh, pairs=[SurfacePair([A_BOTTOM], [B_TOP])], options=ALLOW)
    for faces in ([A_BOTTOM, B_TOP], exterior_faces(mesh)):
        single = Particles(mesh, pairs=[SurfacePair(faces)], options=ALLOW)
        np.testing.assert_allclose(single.forces(), pair.forces(), rtol=1e-12, atol=1e-12 * np.abs(pair.forces()).max())
        assert single.contact.record()["active"] == 41


def test_the_skin_of_a_body_does_not_touch_itself_at_edges_or_through_a_thin_wall():
    # a plate thinner than its facets are wide, and a cube: every outer face in one self-contact surface
    for mesh in (box_mesh((0.04, 0.04, 0.002), (4, 4, 1)), box_mesh((SIDE, SIDE, SIDE), (2, 2, 2))):
        p = Particles(mesh, pairs=[SurfacePair(exterior_faces(mesh), friction=0.3)], velocity=(3.0, -2.0, 1.0))
        report = p.contact.report
        assert report.initial_penetration_count == 0 and not report.notes
        assert report.n_pair_nodes == len(np.unique(mesh.tris))
        dt = 0.9 * p.contact.limit_dt(p.stable_dt)
        p.run(dt, 50)
        seen = p.contact.record()
        assert seen["active"] == 0 and seen["released"] == 0 and seen["missed"] == 0
        assert np.abs(p.forces()).max() == 0.0


# ------------------------------------------------------------------------------------------------ friction
def test_a_block_sliding_on_another_stops_where_coulomb_says():
    mu, speed = 0.3, 1.0
    mesh = stacked(shift=(0.0031, 0.0047))
    bottom = face_nodes(mesh, A_BOTTOM)
    held = np.full(mesh.n_nodes, 7, np.int32)
    held[bottom] = 0  # the lower box is held; of the upper one only the sliding face is followed
    v0 = np.zeros((mesh.n_nodes, 3))
    v0[bottom, 0] = speed
    p = Particles(mesh, pairs=[SurfacePair([A_BOTTOM], [B_TOP], friction=mu)], velocity=v0, held=held, gravity=(0.0, 0.0, -GRAVITY))
    dt = 0.9 * p.contact.limit_dt(p.stable_dt)
    start = p.kinetic()
    stop_time, stop_distance = speed / (mu * GRAVITY), speed**2 / (2.0 * mu * GRAVITY)
    assert stop_distance < 0.005  # it stays on the lower box
    p.run(dt, int(1.5 * stop_time / dt))
    travelled = p.u.numpy()[bottom, 0]
    # the nodes are let go at depth zero and bounce a little on the penalty springs: the stop is right to a few per cent
    np.testing.assert_allclose(travelled, stop_distance, rtol=0.04)
    assert np.abs(p.velocities()[bottom, 0]).max() < 0.02 * speed
    seen = p.contact.record()
    assert seen["friction"] == pytest.approx(start, rel=0.02)
    assert seen["missed"] == 0 and seen["released"] == 0


# ---------------------------------------------------------------------------------------- start penetrations
def test_overlapping_bodies_are_refused_with_place_depth_and_face():
    depth = 3.0e-4
    mesh = stacked(overlap=depth)
    with pytest.raises(InputError) as caught:
        Particles(mesh, pairs=[SurfacePair([A_BOTTOM], [B_TOP])])
    err = caught.value
    assert err.code == "initial_penetration"
    assert err.details["count"] == 41 and err.details["max_depth"] == pytest.approx(depth, rel=1e-9)
    found = err.details["worst"]
    assert len(found) == 20 and all(item["depth"] == pytest.approx(depth, rel=1e-9) for item in found)
    assert all(not item["beyond_cutoff"] for item in found)
    upper = set(body_nodes(mesh, 1).tolist())
    for item in found:
        np.testing.assert_allclose(item["position"], mesh.nodes[item["node"]])
        assert item["face"] == (B_TOP if item["node"] in upper else A_BOTTOM) and item["pair"] == 0
        assert f"CAD face {item['face']}" in item["against"]
    assert "CAD face" in str(err) and "3.000e-04" in str(err)


def test_touching_bodies_start_clean_and_offset_starts_without_force():
    mesh = stacked(overlap=0.0)
    p = Particles(mesh, pairs=[SurfacePair([A_BOTTOM], [B_TOP])])
    assert p.contact.report.initial_penetration_count == 0 and np.abs(p.forces()).max() == 0.0
    depth = 3.0e-4
    mesh = stacked(overlap=depth)
    held = np.full(mesh.n_nodes, 7, np.int32)
    q = Particles(mesh, pairs=[SurfacePair([A_BOTTOM], [B_TOP])], options=ContactOptions(initial_penetration="offset"), held=held)
    assert q.contact.report.initial_penetration_count == 41 and "offset" in q.contact.report.notes[0]
    assert np.abs(q.forces()).max() == 0.0 and q.contact.record()["penalty"] == 0.0
    # pressed in further, only the extra depth carries force: the forces of a fresh contact of that depth
    upper = body_nodes(mesh, 1)
    u = np.zeros((mesh.n_nodes, 3))
    u[upper, 2] = -1.0e-5
    q.u.assign(u)
    q.run(1.0e-9, 1)
    expected = flat_forces(q, face_nodes(mesh, A_BOTTOM), B_TOP, 1.0e-5, +1.0) + flat_forces(q, face_nodes(mesh, B_TOP), A_BOTTOM, 1.0e-5, -1.0)
    np.testing.assert_allclose(q.forces(), expected, rtol=1e-6, atol=1e-6 * np.abs(expected).max())


def test_an_overlap_deeper_than_the_cut_off_is_found_and_gets_no_force():
    # the cut-off is half the height of the tetrahedron behind a facet: 5 mm here
    cutoff = DEFAULT_MAX_PENETRATION * 0.01
    mesh = stacked(overlap=1.2 * cutoff)
    with pytest.raises(InputError) as caught:
        Particles(mesh, pairs=[SurfacePair([A_BOTTOM], [B_TOP])])
    assert caught.value.details["count"] == 41 and all(item["beyond_cutoff"] for item in caught.value.details["worst"])
    p = Particles(mesh, pairs=[SurfacePair([A_BOTTOM], [B_TOP])], options=ALLOW)
    assert np.abs(p.forces()).max() == 0.0
    assert any("cut-off" in note for note in p.contact.report.notes)
    assert p.contact.record()["released"] == 0  # they were never in contact during the run


# -------------------------------------------------------------------------------- where contact is missed
def test_a_node_pushed_deeper_than_the_cut_off_is_released_and_comes_back_without_a_jolt():
    cutoff = DEFAULT_MAX_PENETRATION * 0.01
    mesh = stacked(overlap=0.0)
    p = Particles(mesh, pairs=[SurfacePair([A_BOTTOM], [B_TOP])], held=np.full(mesh.n_nodes, 7, np.int32))
    upper, bottom, dt = body_nodes(mesh, 1), face_nodes(mesh, A_BOTTOM), 1.0e-9

    def to(depth):
        """Drive the (held) upper box to this depth within one step."""
        v = np.zeros((mesh.n_nodes, 3))
        v[upper, 2] = (-depth - p.u.numpy()[upper, 2]) / dt
        p.v.assign(v)
        p.run(dt, 1)
        return p.contact.record()

    def lifted():
        return p.forces()[bottom, 2].sum()

    seen = to(0.9 * cutoff)
    full = lifted()
    assert seen["active"] == 41 and seen["released"] == 0 and full > 0.0
    seen = to(1.1 * cutoff)
    assert seen["active"] == 0 and seen["released"] == 41 and np.abs(p.forces()).max() == 0.0
    # Back within reach of the surface: in contact again. It did not come in through the surface, so the depth it is
    # found at (less twice the way of this step) carries no force: a late find must not throw the node out.
    assert to(1.0001 * cutoff)["released"] == 41
    seen = to(0.9999 * cutoff)
    assert seen["active"] == 41 and lifted() < 1e-3 * full
    to(0.98 * cutoff)  # backing out: no force, and the offset follows
    assert lifted() == 0.0
    to(0.98 * cutoff + 1.0e-5)  # pressed in further from there, the extra depth carries force
    assert lifted() == pytest.approx(full * 1.0e-5 / (0.9 * cutoff), rel=1e-6)
    to(-1.0e-5)
    to(0.9 * cutoff)
    assert lifted() == pytest.approx(full, rel=1e-9)  # once it has been out, the surface acts in full


def test_edges_that_cross_between_nodes_overlap_until_a_node_arrives():
    # two 90 degree edges crossed at right angles: node-to-facet contact sees nothing until a node of one edge
    # reaches the other body, which is after an overlap of up to a quarter of an element edge here
    facet_edge = SIDE / 4.0
    upper = placed(box_mesh((SIDE, SIDE, SIDE), (2, 2, 2)), rotation("x", math.pi / 4.0))  # an edge along x, pointing down
    lower = placed(box_mesh((SIDE, SIDE, SIDE), (2, 2, 2)), rotation("y", math.pi / 4.0))  # an edge along y, pointing up
    rise = SIDE * math.sqrt(2.0)

    def at(p, overlap):
        u = np.zeros((p.mesh.n_nodes, 3))
        u[body_nodes(p.mesh, 1), 2] = -overlap
        p.evaluate(u)
        return p.contact.record()

    for part in (0.25, 0.5):
        mesh = merge([placed(upper, shift=(part * facet_edge, part * facet_edge, rise)), lower])
        faces = exterior_faces(mesh)
        p = Particles(mesh, pairs=[SurfacePair(faces[:6], faces[6:])], held=np.full(mesh.n_nodes, 7, np.int32))
        missed = at(p, 0.95 * part * facet_edge)
        assert missed["active"] == 0 and missed["missed"] == 0 and missed["released"] == 0  # overlapping, and nothing says so
        caught = at(p, 1.05 * part * facet_edge)
        assert caught["active"] >= 2 and np.abs(p.forces()).max() > 0.0


def test_a_search_that_cannot_keep_up_is_counted_as_missed():
    mesh = stacked(overlap=-2.0e-3)  # 2 mm apart
    v0 = np.zeros((mesh.n_nodes, 3))
    v0[body_nodes(mesh, 1), 2] = -300.0
    pair = [SurfacePair([A_BOTTOM], [B_TOP])]
    # with the speed left out of the search reach, the nodes outrun their lists within one chunk of steps
    blind = Particles(mesh, pairs=pair, velocity=v0, options=ContactOptions(search_speed_factor=0.0), chunk=64)
    dt = 0.9 * blind.contact.limit_dt(blind.stable_dt)
    blind.run(dt, 64)
    blind_run = blind.contact.record()
    # the default reach grows with the speed: the same motion is followed, and every node of the sliding face is turned back
    p = Particles(mesh, pairs=pair, velocity=v0, chunk=64)
    p.run(dt, 64)
    seen = p.contact.record()
    assert seen["missed"] == 0 and np.all(p.velocities()[face_nodes(mesh, A_BOTTOM), 2] > -300.0)
    assert blind_run["overrun"] == blind_run["missed"] > 0
    # a candidate list too short for the facets around a node is counted too
    short = Particles(stacked(overlap=1.0e-5, shift=(0.0, 0.0), div_b=(2, 2, 2), size_b=SIDE), pairs=pair,
                      options=ContactOptions(initial_penetration="allow", max_candidates=2))
    seen = short.contact.record()
    assert seen["dropped"] == seen["missed"] > 0


def test_a_node_fast_enough_to_cross_the_cut_off_in_one_step_is_flagged():
    # the cut-off depth of this plate is half its thickness, 1 mm
    plate = box_mesh((0.04, 0.04, 0.002), (4, 4, 1))
    shot = placed(box_mesh((0.004, 0.004, 0.004), (1, 1, 1)), shift=(0.017, 0.019, 0.0025))
    mesh = merge([plate, shot])
    faces = exterior_faces(mesh)
    step = 0.9 * build_contact(mesh, {1: steel(), 2: steel()}, pairs=[SurfacePair(faces[:6], faces[6:])], device="cpu").limit_dt(Particles(mesh).stable_dt)
    assert 2.0 * 2.0e3 * step < 1.0e-3 < 2.0 * 6.0e3 * step  # two sides closing at that speed each, within one step
    for speed, flagged in ((2.0e3, False), (6.0e3, True)):
        v0 = np.zeros((mesh.n_nodes, 3))
        v0[body_nodes(mesh, 2), 2] = -speed
        p = Particles(mesh, pairs=[SurfacePair(faces[:6], faces[6:])], velocity=v0)
        dt = 0.9 * p.contact.limit_dt(p.stable_dt)
        p.run(dt, 2)  # before they touch: the warning comes from the speed alone
        seen = p.contact.record()
        assert (seen["too_fast"] > 0) == flagged and (seen["missed"] > 0) == flagged


# ------------------------------------------------------------------------------------------------ many nodes
def test_thousands_of_nodes_in_contact_at_once():
    depth = 1.0e-6
    mesh = two_boxes((0.3, 0.3, 0.01), (30, 30, 1), (0.0013, 0.0021, 0.01 - depth), (0.31, 0.31, 0.01), (25, 25, 1), (0.0, 0.0, 0.0))
    upper = body_nodes(mesh, 1)
    v0 = np.zeros((mesh.n_nodes, 3))
    v0[upper] = (2.0, 1.0, -1.0)
    runs = []
    for _ in range(2):
        p = Particles(mesh, pairs=[SurfacePair([A_BOTTOM], [B_TOP], friction=0.2)], velocity=v0, options=ALLOW)
        start = momentum(p.mass, p.positions(), p.velocities())
        expected = flat_forces(p, face_nodes(mesh, A_BOTTOM), B_TOP, depth, +1.0) + flat_forces(p, face_nodes(mesh, B_TOP), A_BOTTOM, depth, -1.0)
        np.testing.assert_allclose(p.forces(), expected, rtol=1e-8, atol=1e-8 * np.abs(expected).max())
        seen = p.contact.record()
        assert seen["active"] > 6000 and seen["missed"] == 0
        dt = 0.9 * p.contact.limit_dt(p.stable_dt)
        p.run(dt, 40)
        now = momentum(p.mass, p.positions(), p.velocities())
        np.testing.assert_allclose(now[0], start[0], rtol=0.0, atol=1e-12 * np.linalg.norm(start[0]))
        runs.append((p.forces(), p.velocities(), p.contact.record()))
    assert runs[0][2]["missed"] == 0 and runs[0][2]["friction"] > 0.0
    # the same bits on a second run
    assert np.array_equal(runs[0][0], runs[1][0]) and np.array_equal(runs[0][1], runs[1][1])
    assert runs[0][2]["friction"] == runs[1][2]["friction"] and runs[0][2]["nodal_work"] == runs[1][2]["nodal_work"]


# -------------------------------------------------------------------------------------------------- input
def test_bad_pairs_are_refused():
    mesh = stacked()
    mat = {1: steel(), 2: steel()}

    def build(*pairs, **kw):
        return build_contact(mesh, mat, pairs=pairs, device="cpu", dtype="float64", **kw)

    with pytest.raises(InputError, match="does not have"):
        build(SurfacePair([A_BOTTOM], [77]))
    with pytest.raises(InputError, match="no faces"):
        build(SurfacePair([], [B_TOP]))
    with pytest.raises(InputError, match="friction"):
        build(SurfacePair([A_BOTTOM], [B_TOP], friction=-0.2))
    with pytest.raises(InputError, match="penalty"):
        build(SurfacePair([A_BOTTOM], [B_TOP], penalty=-1.0))
    with pytest.raises(InputError) as caught:
        build(SurfacePair([A_BOTTOM], [A_BOTTOM, 1]))  # faces of one body that share nodes
    assert caught.value.code == "contact_on_shared_nodes"
    with pytest.raises(InputError, match="mass"):
        build(SurfacePair([A_BOTTOM], [B_TOP]), mass=np.ones(3))
    with pytest.raises(InputError, match="stable_dt"):
        build(SurfacePair([A_BOTTOM], [B_TOP]), stable_dt=0.0)
    # a pair may carry its own penalty and friction
    own = build(SurfacePair([A_BOTTOM], [B_TOP], penalty=0.2, friction=0.5))
    assert own.report.penalty == [0.2] and own.frequency_floor == pytest.approx(3.0 * 0.2)
