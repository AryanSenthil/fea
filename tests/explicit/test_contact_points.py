"""Contact at integration points (``ContactOptions.scheme = "points"``): the patch test that contact at nodes fails, and what the
scheme keeps: momentum, the step bound, friction, start overlaps, late finds. Loose lumped masses on the processor unless a test
says otherwise.
"""

import logging

import numpy as np
import pytest
import scipy.sparse as sp
import scipy.sparse.linalg as sla
from explicit_cases import quarter_cylinder
from test_contact_limits import random_scene
from test_contact_search import pin_in_hole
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
from fea.core.testing import BOX_FACES, box_mesh
from fea.explicit import lumped_mass, stable_time_step
from fea.explicit.contact import DEFAULT_PENALTY, ContactOptions, RigidWall, SurfacePair
from fea.explicit.contact_surface import FLAT_RATE, POINTS, exterior_faces, point_faces
from fea.fem.assembly import assemble_stiffness
from fea.fem.recovery import extrapolate_to_nodes, strain_stress_ip

SIDE = 0.02
A_BOTTOM, A_TOP, B_TOP = 5, 6, 12  # CAD faces: z0 and z1 of the first box, z1 of the second
AT_POINTS = ContactOptions(scheme="points")
ALLOW = ContactOptions(scheme="points", initial_penetration="allow")
FLOOR = RigidWall((0.0, 0.0, 0.0), (0.0, 0.0, 1.0))
# Largest error of the stress at a node of the contact face. Measured with "points": below 1e-6 on a wall, 0.0076 between meshes that
# do not match. With "nodes" 0.16 to 0.18 on the wall, 0.45 and 0.18 between the meshes: no smaller on finer ones.
WALL_TOL, PAIR_TOL, NODES_ARE_OFF_BY = 1.0e-4, 0.015, 0.1


def loads_of_a_uniform_pressure(mesh, face) -> np.ndarray:
    """Force of a unit pressure on each node: nothing on the corners of a six-node triangle, a third of its area on each mid node."""
    tris = mesh.tris[mesh.tri_face == face]
    x = mesh.nodes[tris[:, :3]]
    area = 0.5 * np.linalg.norm(np.cross(x[:, 1] - x[:, 0], x[:, 2] - x[:, 0]), axis=1)
    out = np.zeros(mesh.n_nodes)
    np.add.at(out, tris[:, 3:].ravel(), np.repeat(area / 3.0, 3))
    return out


# ------------------------------------------------------------------------------------------------ patch test
def patch_error(scheme, over, under=None) -> float:
    """Elastic blocks pressed together (``under`` None: one block on a rigid wall) by a uniform pressure. The exact stress is the same
    everywhere on any mesh; returned is its largest error at a node of the contact faces, over the pressure. Flat contact is linear
    while everything touches, so its stiffness is read off the module's forces one node at a time."""
    if under is None:
        mesh, faces, contact = box_mesh((SIDE,) * 3, (over,) * 3), [A_BOTTOM], {"walls": [FLOOR]}
    else:
        mesh = two_boxes((SIDE,) * 3, (over, over, 2), (0.0, 0.0, SIDE), (SIDE,) * 3, (under, under, 2), (0.0, 0.0, 0.0))
        faces, contact = [A_BOTTOM, B_TOP], {"pairs": [SurfacePair([A_BOTTOM], [B_TOP])]}
    materials = {int(b): steel() for b in mesh.body_ids()}
    p = Particles(mesh, materials, options=ContactOptions(scheme=scheme), **contact)
    touching, nn, pressure, step = np.unique(np.concatenate([face_nodes(mesh, f) for f in faces])), mesh.n_nodes, 1.0e6, 1.0e-9
    pressed = np.zeros((nn, 3))
    pressed[body_nodes(mesh, 1), 2] = -1.0e-7
    before = p.evaluate(pressed)[:, 2]
    rows = []
    for node in touching:
        pressed[node, 2] += step
        rows.append((before - p.evaluate(pressed)[:, 2]) / step)
        pressed[node, 2] -= step
    contact_stiffness = sp.lil_matrix((3 * nn, 3 * nn))
    contact_stiffness[np.ix_(3 * np.arange(nn) + 2, 3 * touching + 2)] = np.array(rows).T
    held = np.zeros((nn, 3), bool)
    held[:, 0], held[:, 1] = np.abs(mesh.nodes[:, 0]) < 1e-12, np.abs(mesh.nodes[:, 1]) < 1e-12
    held[:, 2] = (np.abs(mesh.nodes[:, 2]) < 1e-12) & (under is not None)
    free, load, u = np.flatnonzero(~held.ravel()), np.zeros((nn, 3)), np.zeros(3 * nn)
    load[:, 2] = -pressure * loads_of_a_uniform_pressure(mesh, A_TOP)
    total = (assemble_stiffness(mesh, materials) + contact_stiffness.tocsr()).tocsc()
    u[free] = sla.splu(total[free][:, free]).solve(load.ravel()[free])
    stress = extrapolate_to_nodes(mesh, strain_stress_ip(mesh, materials, u.reshape(nn, 3))[1])[touching, 2]
    return float(np.abs(stress / -pressure - 1.0).max())


@pytest.mark.parametrize("cells", [2, 3, 5])
def test_a_uniform_pressure_on_a_wall_gives_a_uniform_stress(cells):
    assert patch_error("points", cells) < WALL_TOL


@pytest.mark.parametrize("cells", [(3, 2), (6, 4), (9, 6)])
def test_a_uniform_pressure_between_meshes_that_do_not_match_gives_a_uniform_stress(cells):
    assert patch_error("points", *cells) < PAIR_TOL


@pytest.mark.parametrize("cells", [(2, None), (4, None), (3, 2), (6, 4)])
def test_contact_at_nodes_fails_the_patch_test_on_every_mesh(cells):
    # The known limit of the default scheme, and the reason for this one: corner nodes push although a uniform pressure gives them
    # nothing. If this fails because the error became small, the texts that warn about the stress near a contact are out of date.
    assert patch_error("nodes", *cells) > NODES_ARE_OFF_BY


def test_an_even_depth_gives_the_loads_of_a_uniform_pressure():
    depth, mesh = 1.0e-6, box_mesh((SIDE,) * 3, (3, 3, 2), origin=(0.0, 0.0, -1.0e-6))
    p = Particles(mesh, walls=[FLOOR], options=ALLOW)
    exact = loads_of_a_uniform_pressure(mesh, A_BOTTOM)
    pressure = p.forces()[:, 2].sum() / SIDE**2
    np.testing.assert_allclose(p.forces()[:, 2], pressure * exact, rtol=0.0, atol=1e-9 * pressure * exact.max())
    seen = p.contact.record()
    assert seen["active"] == POINTS * (mesh.tri_face == A_BOTTOM).sum() and seen["max_penetration"] == pytest.approx(depth, rel=1e-9)
    assert seen["penalty"] == pytest.approx(0.5 * pressure * SIDE**2 * depth, rel=1e-9)  # half force times depth


#: Stiffness of a flat face on a wall with contact at points over that with contact at nodes, at the same penalty. Measured:
#: the foot of the Taylor bar's mesh 0.5206 (2 cells across the radius) and 0.5207 (3); boxes 0.44 to 0.65.
FOOT_STIFFNESS_RATIO = {(2, 20): 0.5206, (3, 30): 0.5207}


@pytest.mark.parametrize("cells", list(FOOT_STIFFNESS_RATIO))
def test_at_the_same_penalty_a_flat_foot_is_half_as_stiff_with_contact_at_points_as_with_contact_at_nodes(cells):
    """Both stiffnesses against their closed forms, on the mesh of the Taylor bar (tests/explicit/test_impact_wall.py).

    At nodes every node has a spring in proportion to its own mass: penalty omega^2 times the mass of the foot's nodes. At points
    the whole wall has one stiffness per area, so that an even depth gives an even pressure (the patch test), and the triangle
    with the least mass behind its area sets it, wherever on the surface it lies: penalty omega^2 FLAT_RATE / (largest rate) times
    the area of the foot. That is why a foot goes about twice as deep into a wall with contact at points."""
    mesh = quarter_cylinder(3.2e-3, 32.4e-3, *cells)
    materials = {1: steel()}
    depth = 1.0e-7
    push = np.zeros((mesh.n_nodes, 3))
    push[:, 2] = -depth
    stiffness = {scheme: Particles(mesh, materials, walls=[FLOOR], options=ContactOptions(scheme=scheme, initial_penetration="allow")).evaluate(push)[:, 2].sum() / depth
                 for scheme in ("nodes", "points")}
    mass = lumped_mass(mesh, materials)
    omega2 = (2.0 / stable_time_step(mesh, materials)) ** 2
    foot = mesh.tri_face == BOX_FACES["z0"]
    faces = point_faces(mesh, np.arange(mesh.n_tris), mass)
    area = faces.weight[foot].sum()
    assert area == pytest.approx(np.pi * 3.2e-3**2 / 4.0, rel=1e-4)  # the quarter circle: measured 5e-5 and 1e-5 below
    assert stiffness["nodes"] == pytest.approx(DEFAULT_PENALTY * omega2 * mass[np.unique(mesh.tris[foot])].sum(), rel=1e-9)
    assert stiffness["points"] == pytest.approx(DEFAULT_PENALTY * omega2 * FLAT_RATE / faces.rate.max() * area, rel=1e-9)
    assert stiffness["points"] / stiffness["nodes"] == pytest.approx(FOOT_STIFFNESS_RATIO[cells], abs=1e-3)
    assert faces.rate[foot].max() < faces.rate.max()  # the triangle that sets it is not on the foot: it never touches the wall


# --------------------------------------------------------------------------------------- momentum and friction
@pytest.mark.parametrize("mu", [0.0, 0.2])
def test_a_slanted_hit_keeps_the_momentum_and_the_energy(mu):
    upper = placed(box_mesh((SIDE,) * 3, (2, 2, 2)), rotation("x", 0.04) @ rotation("y", 0.03), shift=(0.0041, 0.0063, 0.0))
    upper = placed(upper, shift=(0.0, 0.0, SIDE + 1.0e-5 - upper.nodes[:, 2].min()))
    mesh = merge([upper, box_mesh((1.6 * SIDE, 1.6 * SIDE, SIDE), (3, 3, 2))])
    faces, top, v0 = exterior_faces(mesh), body_nodes(mesh, 1), np.zeros((mesh.n_nodes, 3))
    v0[top] = (40.0, -25.0, -90.0)
    p = Particles(mesh, pairs=[SurfacePair(faces[:6], faces[6:], friction=mu)], velocity=v0, options=AT_POINTS)
    start, energy = momentum(p.mass, p.positions(), p.velocities()), 0.5 * (p.mass[:, None] * v0**2).sum()
    scale, touched = np.linalg.norm(start[0]), 0
    for _ in range(8):  # they have parted by then; later the loose masses of one body fly through each other
        p.run(0.9 * p.contact.limit_dt(p.stable_dt), 10)
        seen = p.contact.record()
        touched = max(touched, seen["active"])
        now = momentum(p.mass, p.positions(), p.velocities())
        np.testing.assert_allclose(now[0], start[0], rtol=0.0, atol=1e-13 * scale)
        if mu == 0.0:  # the force runs along the line from the point to its closest point: no moment
            np.testing.assert_allclose(now[1], start[1], rtol=0.0, atol=1e-12 * scale * SIDE)
        gained = (p.mass[top, None] * (p.velocities()[top] - v0[top])).sum(axis=0)
        np.testing.assert_allclose(seen["pair_impulse"][0], gained, rtol=0.0, atol=1e-12 * scale)
        assert seen["missed"] == 0 and seen["released"] == 0
    assert touched > 20 and seen["active"] == 0 and gained[2] > 0.2
    kinetic = 0.5 * (p.mass[:, None] * p.velocities() ** 2).sum()
    assert kinetic == pytest.approx(energy - seen["friction"], rel=2e-3)
    assert (seen["friction"] == 0.0) if mu == 0.0 else (seen["friction"] > 0.01 * energy)
    if mu > 0.0:
        assert 0.8 * mu < np.hypot(*seen["pair_impulse"][0, :2]) / seen["pair_impulse"][0, 2] <= mu * (1.0 + 1e-3)


# ------------------------------------------------------------------------------------------------- step bound
def true_and_allowed(mesh, pair, materials, stick, h=1.0e-9):
    """Largest eigenvalue of the differentiated contact force over the element limit, and what the step allows for: the larger of the
    bound the device saw and the one the contact starts from. None when no point touches."""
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
    if nodes.size == 0:
        return None
    allowed = max(contact.record()["frequency_ratio"], contact.frequency_floor)
    stiffness = np.zeros((3 * len(nodes),) * 2)
    for j, node in enumerate(nodes):
        for c in range(3):
            up, down = u0.copy(), u0.copy()
            up[node, c] += h
            down[node, c] -= h
            stiffness[:, 3 * j + c] = -(force(up)[nodes] - force(down)[nodes]).reshape(-1) / (2.0 * h)
    values = np.linalg.eigvals(stiffness / np.repeat(p.mass[nodes], 3)[:, None])
    return np.abs(values).max() / (2.0 / p.stable_dt) ** 2 / allowed


def test_random_faces_edges_and_corners_stay_below_the_bound():
    # A longer sweep of the same scenes (326 with contact) reached 0.88 of what the step allows for.
    rng, ratios = np.random.default_rng(11), []
    for case in range(24):
        mesh, faces, materials = random_scene(rng)
        ratios.append(true_and_allowed(mesh, SurfacePair(*faces, friction=0.9 if case % 2 else 0.0), materials, case % 2 == 1))
    ratios = [r for r in ratios if r is not None]
    assert len(ratios) >= 18 and max(ratios) <= 1.0
    assert np.median(ratios) > 0.3  # and the bound is not so wide that it costs steps for nothing


# ----------------------------------------------------------------------------------- where contact begins and ends
def first_touch(mesh, top) -> float:
    """How far the first body goes down before a contact point feels the second, to a hundredth of ``top``."""
    faces = exterior_faces(mesh)
    p = Particles(mesh, pairs=[SurfacePair(faces[:6], faces[6:])], held=np.full(mesh.n_nodes, 7, np.int32), options=AT_POINTS)
    for depth in np.linspace(0.0, top, 101)[1:]:
        u = np.zeros((mesh.n_nodes, 3))
        u[body_nodes(mesh, 1), 2] = -depth
        p.evaluate(u)
        if p.contact.record()["active"]:
            return float(depth)
    return np.inf


def test_a_sharp_corner_and_crossed_edges_are_felt_a_little_late():
    # A limit of the scheme: its points lie inside the triangles. Measured over random places: a corner that points straight down
    # 0.10 of an element edge (contact at nodes feels it at once), two crossed edges 0.08 to 0.144 (at nodes: up to 0.25).
    cells, edge = 2, SIDE / 2
    corner = placed(box_mesh((SIDE,) * 3, (cells,) * 3), rotation("y", np.arctan(1.0 / np.sqrt(2.0))) @ rotation("x", np.pi / 4))
    corner = placed(corner, shift=(0.0061, 0.0053, SIDE - corner.nodes[:, 2].min()))
    late = first_touch(merge([corner, box_mesh((1.8 * SIDE,) * 2 + (SIDE,), (cells,) * 3)]), 0.25 * edge) / edge
    assert 0.05 < late < 0.13
    upper = placed(box_mesh((SIDE,) * 3, (cells,) * 3), rotation("x", np.pi / 4))
    lower = placed(box_mesh((SIDE,) * 3, (cells,) * 3), rotation("y", np.pi / 4))
    for part in (0.0, 0.25, 0.5):
        assert first_touch(merge([placed(upper, shift=(part * edge, part * edge, SIDE * np.sqrt(2.0))), lower]), 0.5 * edge) < 0.15 * edge


def test_edges_that_lie_flush_carry_in_general_contact():
    # two boxes with the same footprint: contact at nodes takes the nodes on the rim as beside the other box, no point lies on a rim
    mesh = two_boxes((SIDE,) * 3, (2, 2, 2), (0.0, 0.0, SIDE - 1.0e-6), (SIDE,) * 3, (2, 2, 2), (0.0, 0.0, 0.0))
    named = Particles(mesh, pairs=[SurfacePair([A_BOTTOM], [B_TOP])], options=ALLOW)
    general = Particles(mesh, pairs=[SurfacePair(exterior_faces(mesh))], options=ALLOW)
    assert named.contact.record()["active"] == general.contact.record()["active"] == 2 * 8 * POINTS
    for p in (named, general):  # an even pressure up to the rim (the stiffness differs: the weakest triangle of all faces sets it)
        exact, nodes = loads_of_a_uniform_pressure(mesh, B_TOP), face_nodes(mesh, B_TOP)
        down = p.forces()[nodes, 2]
        assert down.sum() < 0.0
        np.testing.assert_allclose(down, down.sum() / exact.sum() * exact[nodes], rtol=0.0, atol=0.01 * np.abs(down).max())


def test_an_overlap_at_the_start_is_refused_with_its_place_or_taken_as_the_start():
    depth = 2.0e-4
    mesh = two_boxes((SIDE,) * 3, (2, 2, 2), (0.0, 0.0, SIDE - depth), (SIDE,) * 3, (3, 3, 2), (0.0, 0.0, 0.0))
    pair = [SurfacePair([A_BOTTOM], [B_TOP])]
    with pytest.raises(InputError) as caught:
        Particles(mesh, pairs=pair, options=AT_POINTS)
    worst = caught.value.details["worst"][0]
    assert caught.value.code == "initial_penetration" and caught.value.details["max_depth"] == pytest.approx(depth, rel=1e-9)
    assert np.linalg.norm(mesh.nodes[worst["node"]] - worst["position"]) < SIDE / 2  # the nearest node, and where the point is
    p = Particles(mesh, pairs=pair, options=ContactOptions(scheme="points", initial_penetration="offset"))
    assert np.abs(p.forces()).max() == 0.0 and p.contact.record()["max_penetration"] == pytest.approx(depth, rel=1e-9)

    def lifted(extra):
        u = np.zeros((mesh.n_nodes, 3))
        u[body_nodes(mesh, 1), 2] = -extra
        return p.evaluate(u)[body_nodes(mesh, 1), 2].sum()

    small = lifted(1.0e-6)
    assert small > 0.0 and lifted(-2.0 * depth) == 0.0
    assert lifted(1.0e-6) == pytest.approx(small * (depth + 1.0e-6) / 1.0e-6, rel=1e-6)  # once out, it acts in full


def test_the_curved_faces_of_a_fitting_pin_do_not_overlap():
    # the flat facets that contact at nodes sees put the pin inside its hole by their sag of 9.5 um; the curved triangles fit
    contact = pin_in_hole(0.0, scheme="points", initial_penetration="allow", initial_penetration_tolerance=0.0)
    assert contact.report.initial_penetration_max < 1.0e-7


@pytest.mark.gpu
@pytest.mark.parametrize("dtype", ["float32", "float64"])
def test_card_and_processor_agree_and_a_repeat_gives_the_same_bits(dtype):
    logging.disable(logging.WARNING)
    try:
        mesh = two_boxes((0.1, 0.1, 0.01), (10, 10, 1), (0.0013, 0.0021, 0.01 - 1.0e-6), (0.11, 0.11, 0.01), (9, 9, 1), (0.0, 0.0, 0.0))
        v0, runs = np.zeros((mesh.n_nodes, 3)), []
        v0[body_nodes(mesh, 1)] = (2.0, 1.0, -1.0)
        for device in ("cpu", None, None):
            p = Particles(mesh, pairs=[SurfacePair([A_BOTTOM], [B_TOP], friction=0.2)], velocity=v0, options=ALLOW, device=device, dtype=dtype)
            assert p.contact.record()["active"] > 3000
            p.run(0.9 * p.contact.limit_dt(p.stable_dt), 40)
            runs.append((p.forces(), p.velocities()))
    finally:
        logging.disable(logging.NOTSET)
    assert all(np.array_equal(a, b) for a, b in zip(runs[1], runs[2], strict=True))
    np.testing.assert_allclose(runs[1][1], runs[0][1], rtol=0.0, atol={"float32": 5.0e-5, "float64": 1.0e-10}[dtype] * np.abs(v0).max())

