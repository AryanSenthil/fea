"""The stable step the contact reports: the true contact frequency against the device bound, and what a long bounce at that step does."""

import numpy as np
import pytest
from test_contact_support import Particles, face_nodes, merge, placed, rotation, steel, two_boxes

from fea.core.testing import box_mesh
from fea.explicit.contact import DEFAULT_PENALTY, ContactOptions, RigidWall, SurfacePair
from fea.explicit.contact_surface import exterior_faces

SIDE = 0.02
A_BOTTOM, B_TOP = 5, 12
ALLOW = ContactOptions(initial_penetration="allow")


def true_and_reported(mesh, pair, materials=None, stick=False, h=1.0e-9):
    """Largest eigenvalue of the differentiated contact force and the device bound, both over the element limit omega_e^2."""
    p = Particles(mesh, materials, pairs=[pair], options=ALLOW)
    contact, dt = p.contact, 1.0e-7
    scal = p.scal.numpy()
    scal[1] = dt
    p.scal.assign(scal)
    no_slip = np.zeros_like(contact.s_ft.numpy())

    def force(u):
        contact.s_ft.assign(no_slip)
        if stick:
            p.v.assign(u / dt)  # the stick springs see the displacement as this step's slip
        return p.evaluate(u)

    u0 = np.zeros((mesh.n_nodes, 3))
    contact.record()
    nodes = np.flatnonzero(np.abs(force(u0)).max(axis=1) > 0.0)
    reported = contact.record()["frequency_ratio"]
    stiffness = np.zeros((3 * len(nodes), 3 * len(nodes)))
    for j, node in enumerate(nodes):
        for c in range(3):
            up, down = u0.copy(), u0.copy()
            up[node, c] += h
            down[node, c] -= h
            stiffness[:, 3 * j + c] = -(force(up)[nodes] - force(down)[nodes]).reshape(-1) / (2.0 * h)
    values = np.linalg.eigvals(stiffness / np.repeat(p.mass[nodes], 3)[:, None])
    return np.abs(values).max() / (2.0 / p.stable_dt) ** 2, reported


def test_a_node_on_its_own_two_pass_partner_has_twice_the_penalty_frequency():
    # two like meshes with every node on a node: each pair of nodes has two springs, k = penalty omega_e^2 m / 2 each on m / 2
    mesh = two_boxes((SIDE,) * 3, (2, 2, 2), (0.0, 0.0, SIDE - 1.0e-6), (SIDE,) * 3, (2, 2, 2), (0.0, 0.0, 0.0))
    true, reported = true_and_reported(mesh, SurfacePair([A_BOTTOM], [B_TOP]))
    assert true == pytest.approx(2.0 * DEFAULT_PENALTY, rel=0.01)
    assert true < reported < 1.6 * true


@pytest.mark.parametrize("ratio", [2, 4])
def test_unequal_meshes_stay_below_the_bound(ratio):
    mesh = two_boxes((SIDE,) * 3, (ratio, ratio, 2), (0.0013, 0.0021, SIDE - 1.0e-6), (1.4 * SIDE, 1.4 * SIDE, SIDE), (1, 1, 1), (0.0, 0.0, 0.0))
    true, reported = true_and_reported(mesh, SurfacePair([A_BOTTOM], [B_TOP]))
    assert DEFAULT_PENALTY < true < reported < 3.0 * true


def random_scene(rng):
    """Two boxes, face on face or an edge or a corner on a face, at a random offset, depth, mesh size and density."""
    na, nb = (int(n) for n in rng.integers(1, 4, 2))
    dx, dy = rng.uniform(0.0, 0.4 * SIDE, 2)
    kind = ("face", "all faces", "edge", "corner")[int(rng.integers(4))]
    depth = float(rng.choice([0.01, 0.1, 0.3, 0.5, 0.7, 0.85])) * 0.5 * SIDE / max(na, nb)  # part of the cut-off depth
    if kind in ("face", "all faces"):
        mesh = two_boxes((SIDE,) * 3, (na,) * 3, (dx, dy, SIDE - depth), (1.4 * SIDE, 1.4 * SIDE, SIDE), (nb,) * 3, (0.0, 0.0, 0.0))
    else:
        turn = rotation("x", np.pi / 4) if kind == "edge" else rotation("x", 0.04) @ rotation("y", 0.03)
        upper = placed(box_mesh((SIDE,) * 3, (na,) * 3), turn @ rotation("z", 0.2))
        upper = placed(upper, shift=(dx, dy, SIDE - depth - upper.nodes[:, 2].min()))
        mesh = merge([upper, box_mesh((1.6 * SIDE, 1.6 * SIDE, SIDE), (nb,) * 3)])
    faces = exterior_faces(mesh)
    materials = {body: steel(density=float(rng.choice([1000.0, 7800.0]))) for body in (1, 2)}
    return mesh, ([A_BOTTOM], [B_TOP]) if kind == "face" else (faces[:6], faces[6:]), materials


def test_random_faces_edges_and_corners_stay_below_the_bound():
    # A longer sweep of the same scenes by the builders (16,000 cases, down to 97 % of the cut-off depth) had one case above the bound,
    # by 13 %; their report is not in the repository. Measured again, with the scenes of this test from other seeds: 3000 scenes, the
    # largest 0.92 of the bound, and 1500 and 800 with 97 % of the cut-off depth among the depths, the largest 0.93 and 0.92. None
    # was above it.
    rng = np.random.default_rng(11)
    ratios = []
    for case in range(60):
        mesh, faces, materials = random_scene(rng)
        stick = case % 2 == 1
        true, reported = true_and_reported(mesh, SurfacePair(*faces, friction=0.9 if stick else 0.0), materials, stick)
        ratios.append(true / reported)
    assert max(ratios) <= 1.0
    assert np.median(ratios) > 0.3  # and the bound is not so wide that it costs steps for nothing


@pytest.mark.parametrize("onto", ["wall", "facets"])
def test_a_long_bounce_at_the_reported_step_neither_gains_nor_loses_energy_on_average(onto):
    # Loose masses let go at random heights, 50 bounces each. A mass meets the spring at a random point of its step, so each
    # bounce changes its energy a little up or down: over many masses the mean stays, and the spread grows as a random walk.
    gravity, speed, n, bounces = 2.0e6, 1.0, 16, 50
    mesh = two_boxes((SIDE, SIDE, SIDE / n), (n, n, 1), (0.0031, 0.0047, SIDE), (1.6 * SIDE, 1.6 * SIDE, SIDE / 10), (13, 13, 1), (0.0, 0.0, 0.9 * SIDE))
    bottom = face_nodes(mesh, A_BOTTOM)
    held = np.full(mesh.n_nodes, 7, np.int32)
    held[bottom] = 0
    height = np.random.default_rng(0).uniform(1.0e-7, 3.0e-7, len(bottom))
    u0, v0 = np.zeros((mesh.n_nodes, 3)), np.zeros((mesh.n_nodes, 3))
    u0[bottom, 2], v0[bottom, 2] = height, -speed
    if onto == "wall":
        where = {"walls": [RigidWall((0.0, 0.0, SIDE), (0.0, 0.0, 1.0), faces=[A_BOTTOM])]}
    else:  # one pass: the masses do not feel each other
        where = {"pairs": [SurfacePair([A_BOTTOM], [B_TOP], two_pass=False)]}
    start = 0.5 * speed**2 + gravity * height
    spread = {}
    for fraction in (0.9, 0.45):
        p = Particles(mesh, held=held, gravity=(0.0, 0.0, -gravity), velocity=v0, displacement=u0, **where)
        dt = fraction * p.contact.limit_dt(p.stable_dt)
        p.run(dt, round(bounces * 2.0 * speed / gravity / dt))
        seen = p.contact.record()
        assert seen["missed"] == 0 and seen["released"] == 0
        z, v = p.u.numpy()[bottom, 2], p.velocities()[bottom, 2]
        free = z > 0.0  # in flight: all energy is kinetic or height
        ratio = (0.5 * v**2 + gravity * z)[free] / start[free]
        assert free.sum() > 0.7 * len(bottom)
        spread[fraction] = (abs(ratio.mean() - 1.0), ratio.std())
    assert spread[0.9][0] < 0.05 and spread[0.9][1] < 0.20
    assert spread[0.45][0] < 0.01 and spread[0.45][1] < 0.04
