"""The force of general contact between each two parts, and general contact beside named contact pairs.

By the contact law alone (``Particles``: the lumped masses of the mesh, with no stiffness of their own) the force between
two parts of one surface is the force of the pair of their faces, and a blow passes on the momentum one body gains and
the other loses. Through the engine, parts at rest on each other carry the weight above them, and a part that touches
itself adds nothing to the momentum it gets from another.
"""

import json

import numpy as np
import pytest
from explicit_cases import material
from impact_cases import join
from test_contact_support import Particles, body_nodes, face_nodes, merge, rotation

from fea.core.errors import InputError
from fea.core.geometry import BodiesById, FacesById
from fea.core.mesh import Mesh, boundary_tris
from fea.core.study import (
    Contact,
    Fixed,
    Gravity,
    MaterialAssignment,
    NonlinearOptions,
    SolverOptions,
    StudySpec,
    TransientOptions,
)
from fea.core.testing import BOX_FACES, box_mesh, tet4_to_tet10
from fea.explicit import (
    ContactSetup,
    ExplicitOptions,
    lumped_mass,
    run_explicit,
    run_explicit_study,
    supported,
)
from fea.explicit import contact as contact_module
from fea.explicit.contact import ContactOptions, SurfacePair, part_rows
from fea.explicit.contact_surface import exterior_faces

pytestmark = pytest.mark.gpu

SIDE = 0.02
STEEL = material(name="steel")
TOP, BOTTOM = BOX_FACES["z1"], BOX_FACES["z0"]
SCHEMES = ("nodes", "points")


# ------------------------------------------------------------------------------------------ by the contact law alone
def boxes(overlap: float, third: bool = False, turned: bool = False) -> Mesh:
    """A box (body 1, CAD faces 1 to 6) ``overlap`` deep in a wider one below it (body 2, faces 7 to 12), moved sideways so
    that no nodes line up; ``third``: a smaller box (body 3, faces 13 to 18) as deep in the top of body 1. ``turned``: the
    same boxes numbered the other way round."""
    parts = [box_mesh((SIDE,) * 3, (2, 2, 2), origin=(0.0031, 0.0047, SIDE - overlap)), box_mesh((1.6 * SIDE, 1.6 * SIDE, SIDE), (3, 3, 2))]
    if third:
        parts.append(box_mesh((SIDE / 2,) * 3, (2, 2, 2), origin=(0.0054, 0.0064, 2.0 * SIDE - 2.0 * overlap)))
    return merge(parts[::-1] if turned else parts)


def law(mesh: Mesh, pairs, scheme: str = "nodes", **more) -> Particles:
    return Particles(mesh, pairs=pairs, options=ContactOptions(initial_penetration="allow", scheme=scheme), device=None, **more)


def test_one_surface_gives_the_force_between_each_two_parts_as_the_pair_of_their_faces_does():
    mesh = boxes(2.0e-5, third=True)
    whole = law(mesh, [SurfacePair(exterior_faces(mesh))]).contact
    seen = whole.record()
    between, within = part_rows(whole.report)
    assert between == [(0, [1], [2]), (0, [1], [3]), (0, [2], [3])] and within == [(0, [1]), (0, [2]), (0, [3])]
    below = law(mesh, [SurfacePair([BOTTOM], [6 + TOP])]).contact.record()  # on body 1 from body 2
    above = law(mesh, [SurfacePair([TOP], [12 + BOTTOM])]).contact.record()  # on body 1 from body 3
    assert below["pair_force"][0, 2] > 1.0e5 and above["pair_force"][0, 2] < -1.0e4  # pushed up from below and down from above
    expected = np.array([below["pair_force"][0], above["pair_force"][0], np.zeros(3)])  # bodies 2 and 3 do not touch
    # measured: 3.8e-14 of the larger force apart (the two runs sum in whole numbers of different size)
    np.testing.assert_allclose(seen["part_force"], expected, rtol=0.0, atol=4.0e-13 * np.abs(expected).max())
    assert seen["part_active"].tolist() == [below["active"], above["active"], 0] == [41, 29, 0]
    assert not seen["within_force"].any() and not seen["within_active"].any() and not seen["part_impulse"].any()


@pytest.mark.parametrize("scheme", SCHEMES)
def test_numbered_the_other_way_round_the_force_between_two_parts_turns_round(scheme):
    """What the first part feels from the second is minus what the second feels from the first: the row holds the force on
    the part with the lower number, and here that is once the upper box and once the lower."""
    one, other = boxes(2.0e-5), boxes(2.0e-5, turned=True)
    on_upper = law(one, [SurfacePair(exterior_faces(one))], scheme).contact.record()["part_force"]
    on_lower = law(other, [SurfacePair(exterior_faces(other))], scheme).contact.record()["part_force"]
    assert on_upper.shape == (1, 3) and on_upper[0, 2] > 1.0e5
    # sums of whole numbers: measured equal to the last bit; the limit is rounding
    np.testing.assert_allclose(on_lower, -on_upper, rtol=1.0e-13, atol=0.0)


@pytest.mark.parametrize("scheme", SCHEMES)
def test_the_impulse_between_two_parts_is_the_momentum_one_gains_and_the_other_loses(scheme):
    mesh = boxes(-1.0e-6)
    upper, lower = body_nodes(mesh, 1), body_nodes(mesh, 2)
    start = np.zeros((mesh.n_nodes, 3))
    start[upper] = (3.0, -2.0, -50.0)
    p = law(mesh, [SurfacePair(exterior_faces(mesh), friction=0.3)], scheme, velocity=start)
    step = 0.9 * p.contact.limit_dt(p.stable_dt)
    p.run(step, 40)  # the upper box strikes the lower one at a slant and has left it again
    seen = p.contact.record()
    impulse = seen["part_impulse"][0]
    assert seen["active"] == 0 and impulse[2] > 0.3 and np.hypot(*impulse[:2]) > 0.02  # it was pushed back up, and friction held it
    gained = (p.mass[upper, None] * (p.velocities()[upper] - start[upper])).sum(axis=0)
    lost = (p.mass[lower, None] * p.velocities()[lower]).sum(axis=0)
    # measured: 2.4e-16 of the impulse at most, on both devices; rounding, which differs from device to device
    np.testing.assert_allclose(gained, impulse, rtol=0.0, atol=5.0e-15 * np.abs(impulse).max())
    np.testing.assert_allclose(lost, -impulse, rtol=0.0, atol=5.0e-15 * np.abs(impulse).max())
    assert np.abs(seen["pair_impulse"][0]).max() < 0.3 * impulse[2]  # the one row of the surface is a sum that cancels: not this


def test_why_stacked_parts_of_the_same_outline_need_a_named_pair():
    """Two boxes of the same outline, the upper 2e-5 m into the lower. In general contact a node on the rim of a touching
    face is compared with every face of the other box, and it lies in one of that box's side faces: that facet is the
    nearest, at no distance, and a node at no distance from a facet has no direction to be pushed in. A named pair
    compares it with the opposite face alone, 2e-5 m away. Contact points lie inside the triangles: none is on a rim."""
    depth = 2.0e-5
    mesh = merge([box_mesh((SIDE,) * 3, (2, 2, 2)), box_mesh((SIDE,) * 3, (3, 3, 3), origin=(0.0, 0.0, SIDE - depth))])
    on_rim = (np.minimum(mesh.nodes[:, :2], SIDE - mesh.nodes[:, :2]) < 1.0e-12).any(axis=1)  # in a side face of both boxes
    touching = np.concatenate([face_nodes(mesh, TOP), face_nodes(mesh, 6 + BOTTOM)])
    assert on_rim[face_nodes(mesh, TOP)].sum() == 16 and on_rim[face_nodes(mesh, 6 + BOTTOM)].sum() == 24
    faces = exterior_faces(mesh)
    pair = SurfacePair([TOP], [6 + BOTTOM])

    def look(pairs, scheme="nodes"):
        contact = law(mesh, pairs, scheme).contact
        return contact, contact.record(), contact.gid.numpy()[contact.s_cn.numpy()]

    contact, named, node = look([pair])
    assert named["active"] == 74 and (contact.s_stat.numpy() == 1).all() and on_rim[node].sum() == 40  # every node of both faces, rim included
    sign = np.where(mesh.nodes[node, 2] > SIDE - 0.5 * depth, 1.0, -1.0)  # the force on the lower box: minus that on a node of it
    of_inner_nodes = (sign[:, None] * contact.s_f.numpy())[~on_rim[node]].sum(axis=0)

    contact, alone, node = look([SurfacePair(faces)])
    met, rim = np.isin(node, touching), on_rim[node]
    active = contact.s_stat.numpy() == 1
    assert alone["active"] == 34 and active[met & ~rim].all() and not active[rim].any()  # the 9 + 25 nodes inside the faces, no rim node
    # the nearest facet of a rim node is at no distance (measured: 6.5e-19 m at most, which is rounding; the kernel takes
    # less than 1e-17 m for none): it is not the touching face, 2e-5 m away
    assert contact.s_pen.numpy()[met & rim].max() < 1.0e-17
    hit = mesh.tri_face[contact._f_tri[contact.s_hit.numpy()[met & rim]]]
    assert np.isin(hit, [1, 2, 3, 4, 7, 8, 9, 10]).all()  # it is a side face (x0, x1, y0 or y1 of either box)
    # so the force between the boxes is that of the inner nodes of the named pair (measured: 4.5e-13 of it apart, the unit
    # of the whole-number sums), which lacks the shares of the rim nodes: 65.5 % of the named pair's is left
    np.testing.assert_allclose(alone["part_force"][0], of_inner_nodes, rtol=0.0, atol=5.0e-12 * np.abs(of_inner_nodes).max())
    assert 0.6 < alone["part_force"][0, 2] / named["pair_force"][0, 2] < 0.7

    # the pair named and general contact on every face beside it: the pair carries as it does alone and general contact
    # nothing, because the nodes of the pair's faces are not tested against the other box in general contact
    beside = (((TOP,), (6 + BOTTOM,)),)
    contact, both, node = look([pair, SurfacePair(faces, beside=beside)])
    assert np.array_equal(both["pair_force"][0], named["pair_force"][0]) and both["active"] == 74
    assert not both["part_force"].any() and not both["part_active"].any() and not both["pair_force"][1].any()
    assert contact.report.self_surfaces[0]["left_to_pairs"] == [{"beside": 0, "faces": [TOP], "bodies": [[2]]},
                                                                {"beside": 0, "faces": [6 + BOTTOM], "bodies": [[1]]}]
    offsets, parts = contact._skip  # per entry of both pairs: the parts it is not tested against
    of_general = contact.s_pair.numpy() == 1
    assert np.array_equal(np.diff(offsets), (of_general & np.isin(node, touching)).astype(int)) and len(parts) == 74
    lower = node[np.repeat(np.arange(len(node)), np.diff(offsets))] < box_mesh((SIDE,) * 3, (2, 2, 2)).n_nodes  # nodes of the box below
    assert np.array_equal(parts, np.where(lower, 1, 0))  # each against the part of the other box (parts count from 0)
    # told nothing of the pair, general contact holds the 34 inner nodes a second time, with the force it has alone on top of the pair's
    _, twice, _ = look([pair, SurfacePair(faces)])
    assert twice["active"] == 74 + 34 and np.array_equal(twice["part_force"][0], alone["part_force"][0])
    with pytest.raises(InputError, match="beside is for one surface against itself"):
        law(mesh, [SurfacePair([TOP], [6 + BOTTOM], beside=beside)])

    # contact at points: the same points carry in general contact as in the named pair
    assert look([pair], "points")[1]["active"] == 312 == look([SurfacePair(faces)], "points")[1]["part_active"][0]


def test_a_third_part_on_the_edge_of_a_named_face_is_held_as_it_is_without_the_pair():
    """A block (body 1), a small block in the middle of its top face with the two faces named as a pair (body 2), and a
    plate (body 3) whose flat underside lies at 45 degrees on a top edge of the block, the edge 2e-5 m inside the plate.
    That edge is the border of the pair's face. Its nodes are left to the pair against body 2 alone: the plate they meet
    in general contact, exactly as they do when no pair is named."""
    depth = 2.0e-5
    flat = box_mesh((0.04, 0.03, 0.01), (1, 1, 1))
    turn = rotation("y", np.pi / 4)  # the outward normal of the underside, -z, becomes (-1, 0, -1) / sqrt(2)
    inward = np.array([1.0, 0.0, 1.0]) / np.sqrt(2.0)
    at = np.array([SIDE, -0.005, SIDE]) - depth * inward - 0.01 * turn @ np.array([1.0, 0.0, 0.0])  # the edge half way between two rows of nodes
    plate = Mesh(nodes=flat.nodes @ turn.T + at, tets=flat.tets, tet_body=flat.tet_body, tris=flat.tris, tri_face=flat.tri_face,
                 tri_tet=flat.tri_tet, tri_local=flat.tri_local)
    mesh = merge([box_mesh((SIDE,) * 3, (2, 2, 2)), box_mesh((SIDE / 2,) * 3, (2, 2, 2), origin=(0.0031, 0.0047, SIDE - depth)), plate])
    faces = exterior_faces(mesh)
    on_edge = np.flatnonzero((np.abs(mesh.nodes[:, 0] - SIDE) < 1e-12) & (np.abs(mesh.nodes[:, 2] - SIDE) < 1e-12))
    assert len(on_edge) == 5 and np.isin(on_edge, face_nodes(mesh, TOP)).all()  # the edge's nodes are nodes of the pair's face

    def on_block_from_plate(pairs):
        contact = law(mesh, pairs).contact
        seen = contact.record()
        row = [key[1:] for key in part_rows(contact.report)[0]].index(([1], [3]))
        node = contact.gid.numpy()[contact.s_cn.numpy()]
        held = np.isin(node, on_edge) & (contact.s_stat.numpy() == 1) & (contact.s_pair.numpy() == len(pairs) - 1)
        return seen["part_force"][row], int(seen["part_active"][row]), int(held.sum())

    alone, n_alone, edge_alone = on_block_from_plate([SurfacePair(faces)])
    beside, n_beside, edge_beside = on_block_from_plate([SurfacePair([TOP], [6 + BOTTOM]), SurfacePair(faces, beside=(((TOP,), (6 + BOTTOM,)),))])
    assert n_alone == n_beside == 5 and edge_alone == edge_beside == 5  # the five nodes of the edge, held in general contact
    # the plate pushes along its normal: as much sideways as down, and nothing along the edge (measured: 93,105 N each way)
    assert alone[0] == alone[2] < -9.0e4 and alone[1] == 0.0
    assert np.array_equal(beside, alone)  # sums in whole numbers of the same size: equal to the last bit


def test_a_surface_that_has_no_two_parts_or_too_many_says_why_it_gives_no_force_between_parts(monkeypatch):
    single = box_mesh((SIDE,) * 3, (2, 2, 2))
    contact = law(single, [SurfacePair(exterior_faces(single))]).contact
    assert contact.report.self_surfaces == [{"pair": 0, "n_parts": 1, "parts": [], "why_not": contact.report.self_surfaces[0]["why_not"],
                                             "left_to_pairs": []}]
    assert "lies on one part" in contact.report.self_surfaces[0]["why_not"] and "part_force" not in contact.record() and contact.n_rows == 0
    two = boxes(2.0e-5)
    monkeypatch.setattr(contact_module, "MAX_SPLIT_PARTS", 1)
    contact = law(two, [SurfacePair(exterior_faces(two))]).contact
    assert "lies on 2 parts, more than the 1" in contact.report.self_surfaces[0]["why_not"] and contact.report.self_surfaces[0]["parts"] == []
    assert "part_force" not in contact.record() and part_rows(contact.report) == ([], [])
    monkeypatch.undo()
    named = law(two, [SurfacePair([BOTTOM], [6 + TOP])]).contact  # named pairs alone: nothing of this is set up or run
    assert named.report.self_surfaces == [] and named.n_rows == 0 and not hasattr(named, "kp") and "part_force" not in named.record()


# ------------------------------------------------------------------------------------------ through the engine
RUBBER = material(name="rubber", E=10e6, nu=0.4, rho=1100.0)


def blow(**options):
    """A rubber block thrown at 20 m/s onto a wider one, both free, in general contact; no record but the first and the last,
    so that the run goes in long stretches of steps."""
    mesh = merge([box_mesh((SIDE,) * 3, (3, 3, 3), origin=(0.0023, 0.0031, SIDE + 1.0e-4)), box_mesh((1.3 * SIDE, 1.3 * SIDE, SIDE), (4, 4, 3))])
    start = np.zeros((mesh.n_nodes, 3))
    start[body_nodes(mesh, 1)] = (0.0, 0.0, -20.0)
    result = run_explicit(mesh, {1: RUBBER, 2: RUBBER}, duration=1.5e-3, initial_velocity=start, output_interval=1.5e-3, dtype="float64",
                          contact=ContactSetup(pairs=(SurfacePair(exterior_faces(mesh)),)),
                          options=ExplicitOptions(material_model="neo_hookean", energy_balance_limit=None, **options))
    return mesh, start, result


def test_the_sums_between_parts_are_taken_back_with_a_repeated_stretch_and_change_nothing_in_the_run(monkeypatch):
    mesh, start, result = blow()
    assert result.rollbacks >= 1  # the blocks are squashed, the stable step falls, and a stretch of steps is done again
    parts = result.contact["parts"]
    assert parts["rows"] == [{"pair": 0, "bodies_a": [1], "bodies_b": [2]}] and parts["within"] == []
    impulse, velocity = parts["impulse"][-1, 0], result.steps[-1].node_fields["velocity"]
    mass = lumped_mass(mesh, {1: RUBBER, 2: RUBBER})
    upper, lower = body_nodes(mesh, 1), body_nodes(mesh, 2)
    assert impulse[2] > 0.19 and parts["active"][-1, 0] == 0  # it has bounced off (measured: 0.201 N s; it came with 0.176 N s)
    # measured: 9.6e-16 and 1.4e-15 of the impulse. A stretch counted twice would be off by a large part of it.
    np.testing.assert_allclose((mass[upper, None] * (velocity[upper] - start[upper])).sum(axis=0), impulse, rtol=0.0, atol=1.5e-14 * impulse[2])
    np.testing.assert_allclose((mass[lower, None] * velocity[lower]).sum(axis=0), -impulse, rtol=0.0, atol=1.5e-14 * impulse[2])

    monkeypatch.setattr(contact_module, "MAX_SPLIT_PARTS", 1)  # the same run without the sums between parts
    _, _, plain = blow()
    assert "parts" not in plain.contact and plain.contact["report"].self_surfaces[0]["parts"] == []
    assert plain.n_steps == result.n_steps and plain.rollbacks == result.rollbacks
    for field in ("displacement", "velocity", "stress"):
        assert np.array_equal(plain.steps[-1].node_fields[field], result.steps[-1].node_fields[field])
    for key in ("pair_force", "pair_impulse", "active", "max_penetration"):
        assert np.array_equal(plain.contact[key], result.contact[key])
    assert all(np.array_equal(plain.energy[key], result.energy[key]) for key in result.energy)


G = 1.0e4  # m/s^2: the weights are 624 N (each of the two blocks) and 78 N (the small one)
STACK_TIME = 8.0e-4
SOFT = material(name="soft", E=2.0e9, nu=0.45, rho=1200.0)


def stack() -> Mesh:
    """A block (body 1, held at its bottom), a block of the same outline on it (body 2: the faces touch all over, the edges
    are flush, the meshes do not match) and a small block on that (body 3), 1e-7 m above it and off centre."""
    return join([box_mesh((SIDE,) * 3, (2, 2, 2)), box_mesh((SIDE,) * 3, (3, 3, 3), origin=(0.0, 0.0, SIDE)),
                 box_mesh((SIDE / 2,) * 3, (2, 2, 2), origin=(0.0031, 0.0047, 2.0 * SIDE + 1.0e-7))])


def stack_study(scheme: str, named: bool, bodies: int = 3, **extra) -> StudySpec:
    """The stack under gravity, damped by mass until it rests; general contact everywhere, with or without the two flush
    faces named as a contact pair. ``bodies``: how many bodies the mesh has."""
    return StudySpec(
        name="stack", type="dynamic", materials=[MaterialAssignment(bodies=BodiesById(ids=[body]), material=STEEL) for body in range(1, bodies + 1)],
        contacts=[Contact(kind="frictionless", faces_a=FacesById(ids=[TOP]), faces_b=FacesById(ids=[6 + BOTTOM]))] if named else [],
        supports=[Fixed(faces=FacesById(ids=[BOTTOM]))], loads=[Gravity(acceleration=(0.0, 0.0, -G))],
        nonlinear=NonlinearOptions(large_deformation=False, plasticity=False),
        transient=TransientOptions(duration=STACK_TIME, scheme="explicit", rayleigh_alpha=3.0e5),
        solver=SolverOptions(precision="double", extra={"explicit_general_contact": True, "explicit_contact_scheme": scheme,
                                                        "explicit_energy_interval": STACK_TIME / 40, **extra}))


@pytest.fixture(scope="module")
def stacked():
    """The stack run three ways: (scheme, pair named) -> result."""
    mesh = stack()
    materials = {1: STEEL, 2: STEEL, 3: STEEL}
    return mesh, {key: run_explicit_study(mesh, stack_study(*key), materials) for key in (("nodes", True), ("points", True), ("nodes", False))}


def weights(mesh: Mesh) -> list[float]:
    mass = lumped_mass(mesh, {1: STEEL, 2: STEEL, 3: STEEL})
    return [float(mass[np.unique(mesh.tets[mesh.tet_body == body])].sum() * G) for body in (1, 2, 3)]


def check(result, name: str):
    return next(c for c in result.checks if c.name == name)


def left_to(first: int, second: int) -> list[dict]:
    """What general contact leaves to contacts[0] of CAD faces ``first`` (on body 1) and ``second`` (on body 2), as the summary has it."""
    return [{"contact": "contacts[0] (frictionless)", "faces": [first], "not_against": [[2]]},
            {"contact": "contacts[0] (frictionless)", "faces": [second], "not_against": [[1]]}]


#: The stack at rest after 8e-4 s, as shares of the weight carried: (the named pair off, its sideways force, the row of general
#: contact off, its sideways force), each ten times what was measured with that scheme. Measured with contact at nodes: 5.3e-8,
#: 5.9e-6, 4.3e-7, 7.6e-7; at points: 5.2e-11, 5.7e-7, 1.4e-10, 9.3e-7. Sideways nothing holds the blocks but the damping, so
#: that dies out slowly.
STACK_LIMITS = {"nodes": (5.3e-7, 5.9e-5, 4.3e-6, 7.6e-6), "points": (5.2e-10, 5.7e-6, 1.4e-9, 9.3e-6)}


@pytest.mark.parametrize("scheme", SCHEMES)
def test_general_contact_beside_a_named_pair_of_flush_faces_carries_the_weight_above(stacked, scheme):
    mesh, results = stacked
    assert supported(stack_study(scheme, True)) == (True, "")
    result = results[scheme, True]
    _, middle, small = weights(mesh)
    assert middle == pytest.approx(624.0, rel=1e-12) and small == pytest.approx(78.0, rel=1e-12)
    summary = result.summary["contact"]
    pair, caught = summary["pairs"]
    assert pair["name"] == "contacts[0] (frictionless)" and caught["name"] == "general contact: body 2 and body 3"
    assert (caught["bodies_a"], caught["bodies_b"]) == ([2], [3]) and "bodies_a" not in pair
    at_rest = np.array(result.summary["contact_history"]["pair_force"][-1])  # after 8e-4 s the stack has settled
    pair_off, pair_aside, general_off, general_aside = STACK_LIMITS[scheme]
    # the named pair: on the lower block from the middle one, which carries the small one too
    assert at_rest[0, 2] == pytest.approx(-(middle + small), rel=pair_off) and np.abs(at_rest[0, :2]).max() < pair_aside * (middle + small)
    # general contact: on the middle block from the small one
    assert at_rest[1, 2] == pytest.approx(-small, rel=general_off) and np.abs(at_rest[1, :2]).max() < general_aside * small
    assert result.steps[-1].meta["contact"]["pair_force"] == result.summary["contact_history"]["pair_force"][-1]
    assert np.array(result.summary["contact_history"]["pair_impulse"]).shape[1:] == (2, 3)
    # between the two flush blocks general contact carries nothing: there it leaves their faces to the pair, and it says so
    whole = summary["general"]
    assert whole["left_to_pairs"] == left_to(TOP, 6 + BOTTOM) and whole["parts"] == [[1], [2], [3]] and whole["within"] == []
    assert ("node" if scheme == "nodes" else "contact point") in whole["how_summed"] and whole["why_no_force"] is None
    said = " ".join(a.text for a in result.assumptions)
    place = "nodes" if scheme == "nodes" else "contact points"
    assert "General contact keeps every outer face, those of the contact pairs too" in said
    assert f"the {place} of CAD face(s) [{TOP}] are not tested against body 2 (contacts[0] (frictionless) holds them there)" in said
    assert "force on the first-named part from the second" in said and "goes behind another face of that part is not held" in said
    made = check(result, "contact_made")
    assert made.status == "pass" and set(made.details["first_contact"]) == {"contacts[0] (frictionless)", "general contact"}
    if scheme == "nodes":  # the flush edges are those of the pair's faces: the pair holds their nodes
        assert check(result, "contact_flush_edges").status == "pass" and "held by their pairs" in check(result, "contact_flush_edges").message
    assert all(c.status == "pass" for c in result.checks)
    json.dumps(result.summary, allow_nan=False)


def test_general_contact_alone_carries_the_stack_on_fewer_nodes_and_warns_of_the_flush_edges(stacked):
    mesh, results = stacked
    alone, beside = results["nodes", False], results["nodes", True]
    _, middle, small = weights(mesh)
    rows = alone.summary["contact"]["pairs"]
    assert [row["name"] for row in rows] == ["general contact: body 1 and body 2", "general contact: body 2 and body 3"]
    at_rest = np.array(alone.summary["contact_history"]["pair_force"][-1])
    # measured: 1.3e-7 and 9.7e-7 of the weights off
    assert at_rest[0, 2] == pytest.approx(-(middle + small), rel=1.3e-6) and at_rest[1, 2] == pytest.approx(-small, rel=1.0e-5)
    flush = check(alone, "contact_flush_edges")
    assert flush.status == "warn" and flush.details["pairs"][0]["bodies"] == [1, 2]
    assert "Name the touching faces as contact pairs" in flush.message and "general contact stays on for everything else" in flush.message
    # the rim nodes carry nothing, so the blocks sink deeper into each other (measured: 8.37e-8 m against 4.34e-8 m, 1.93 times)
    depth = alone.summary["contact"]["max_penetration"] / beside.summary["contact"]["max_penetration"]
    assert 1.5 < depth < 2.5
    assert alone.summary["contact"]["general"]["left_to_pairs"] == []


def test_a_node_of_a_named_face_must_be_left_to_its_pair_against_the_whole_of_the_other_part():
    """A steel block on a softer one of the same outline, the pair of their faces named and general contact beside it.
    The soft block bulges under the weight, and a rim node of the steel block, tested against the side faces of the soft
    one as well, is found behind them: part of the weight then goes through the side faces. So general contact does not
    test the nodes of a pair's face against any face of the pair's other part (``beside``); to keep it off the pair's two
    faces alone is not enough."""
    mesh = join([box_mesh((SIDE,) * 3, (2, 2, 2)), box_mesh((SIDE,) * 3, (3, 3, 3), origin=(0.0, 0.0, SIDE))])
    materials = {1: SOFT, 2: STEEL}
    weight = float(lumped_mass(mesh, materials)[body_nodes(mesh, 2)].sum() * G)
    held = np.unique(mesh.tris[mesh.tri_face == BOTTOM])
    every = tuple(exterior_faces(mesh))
    rest = tuple(face for face in every if face not in (TOP, 6 + BOTTOM))

    def at_rest(general):
        setup = ContactSetup(pairs=(SurfacePair((TOP,), (6 + BOTTOM,)), general))
        result = run_explicit(mesh, materials, duration=5.0e-4, fixed_dofs=(3 * held[:, None] + np.arange(3)).ravel(), output_interval=5.0e-4,
                              dtype="float64", contact=setup, options=ExplicitOptions(mass_damping=5.0e4, body_acceleration=(0.0, 0.0, -G),
                                                                                       energy_interval=5.0e-4 / 40))
        return result.contact["pair_force"][-1, 0], result.contact["parts"]["force"], result.contact["parts"]["active"]

    named, between, active = at_rest(SurfacePair(every, beside=(((TOP,), (6 + BOTTOM,)),)))
    # measured after 5e-4 s: 2.6e-4 of the weight off (the steel block still creeps sideways on the bulged face)
    assert named[2] == pytest.approx(-weight, rel=2.6e-3) and not between.any() and not active.any()
    named, between, active = at_rest(SurfacePair(rest))  # general contact on the other faces, and no word of the pair
    # measured: 24 rim nodes behind the side faces, which carry 27.8 N of the 624 N; the pair then shows 4.4 % too much
    assert active.max() == 24 and between[-1, 0, 2] > 0.02 * weight and -named[2] > 1.02 * weight


#: A block on a face of a named pair, at rest after 8e-4 s, as shares of a block's weight: (the named pair off, its sideways
#: force, the row of general contact off, its sideways force), each ten times what was measured with that scheme. Measured
#: with contact at nodes: 3.6e-12, 1.3e-6, 3.6e-12, 1.9e-6; at points: 1.2e-11, 7.0e-7, 8.9e-12, 1.1e-6. Over the last
#: quarter of the event the forces still swing by 3.7e-11 (nodes) and 4.8e-11 (points) of the weight.
ON_FACE_LIMITS = {"nodes": (3.6e-11, 1.3e-5, 3.6e-11, 1.9e-5), "points": (1.2e-10, 7.0e-6, 8.9e-11, 1.1e-5)}


@pytest.mark.parametrize("scheme", SCHEMES)
def test_a_part_that_stands_on_a_face_of_a_named_pair_is_held_by_general_contact(scheme):
    """A plate held below (body 1), a block on it with their two faces named as a pair (body 2), and a second block on the
    same top face, 1e-7 m above it (body 3), which no pair names. General contact keeps the pair's face, so it carries the
    second block: its weight is the force between bodies 1 and 3. The second block stands 2.8 mm and 4.7 mm from side
    faces of the plate, nearer than the depth to which a node behind a face is looked for (5 mm here): with the pair's
    face taken out of general contact its nodes were found behind those side faces, or behind nothing, and it fell through."""
    mesh = join([box_mesh((3 * SIDE, 1.5 * SIDE, SIDE), (6, 3, 2)), box_mesh((SIDE,) * 3, (2, 2, 2), origin=(0.0031, 0.0047, SIDE)),
                 box_mesh((SIDE,) * 3, (2, 2, 2), origin=(0.0372, 0.0047, SIDE + 1.0e-7))])
    result = run_explicit_study(mesh, stack_study(scheme, True), {1: STEEL, 2: STEEL, 3: STEEL})
    _, named, other = weights(mesh)
    assert named == pytest.approx(624.0, rel=1e-12) and other == pytest.approx(624.0, rel=1e-12)
    summary = result.summary["contact"]
    assert [row["name"] for row in summary["pairs"]] == ["contacts[0] (frictionless)", "general contact: body 1 and body 3"]
    at_rest = np.array(result.summary["contact_history"]["pair_force"][-1])
    pair_off, pair_aside, general_off, general_aside = ON_FACE_LIMITS[scheme]
    assert at_rest[0, 2] == pytest.approx(-named, rel=pair_off) and np.abs(at_rest[0, :2]).max() < pair_aside * named
    assert at_rest[1, 2] == pytest.approx(-other, rel=general_off) and np.abs(at_rest[1, :2]).max() < general_aside * other
    # it rests on the plate. Measured: its nodes are 3.8e-7 m (nodes) and 4.0e-7 m (points) lower on average, by what the
    # plate gives and the contact goes in; a block that nothing held would be 2.7e-5 m lower (g / alpha times 8e-4 s)
    sunk = -float(result.steps[-1].node_fields["displacement"][body_nodes(mesh, 3), 2].mean())
    assert 1.0e-7 < sunk < 4.0e-6 and summary["released"] == 0
    assert summary["general"]["left_to_pairs"] == left_to(TOP, 6 + BOTTOM) and summary["general"]["parts"] == [[1], [2], [3]]
    assert all(c.status == "pass" for c in result.checks) and "separate_parts" not in [c.name for c in result.checks]
    assert set(check(result, "contact_made").details["first_contact"]) == {"contacts[0] (frictionless)", "general contact"}


def test_general_contact_beside_a_pair_with_nothing_to_catch_says_what_it_did_not_touch():
    """Two flush blocks with their touching faces named, and general contact on: it has nothing to catch. The faces of the
    pair lie on each other, but that is not the distance general contact still has to close: the nearest nodes it tests
    against the other block are the first row of the upper block above its bottom face, a sixth of its side up (three
    elements along a side, a node every sixth)."""
    mesh = join([box_mesh((SIDE,) * 3, (2, 2, 2)), box_mesh((SIDE,) * 3, (3, 3, 3), origin=(0.0, 0.0, SIDE))])
    result = run_explicit_study(mesh, stack_study("nodes", True, bodies=2), {1: STEEL, 2: STEEL})
    made = check(result, "contact_made")
    assert made.status == "pass" and set(made.details["first_contact"]) == {"contacts[0] (frictionless)"}
    # measured: 1.6e-5 of it less than a sixth of the side (the weight presses the blocks together)
    assert made.details["never_touched"] == {"general contact": pytest.approx(SIDE / 6, rel=1.6e-4)}
    assert "General contact: the nearest nodes are still 0.00333 m apart (what it leaves to the contact pairs is not counted)" in made.message
    pair, none = result.summary["contact"]["pairs"]
    assert none["name"] == "general contact: no two parts touched" and "note" not in none and "why_no_force" not in none
    assert none["peak_force"] == 0.0 and none["impulse"] == [0.0, 0.0, 0.0] and none["first_contact"] is None
    assert pair["peak_force"] > 600.0 and result.summary["contact"]["general"]["first_contact"] is None
    assert all(c.status == "pass" for c in result.checks)


# ------------------------------------------------------------------------------------------ a part that touches itself
CELL = 0.01


def clamp(gap: float = 2.0e-6) -> Mesh:
    """A block of 3 x 2 x 3 cells with a slot: of the middle layer only the first column is kept, as the web between a lower
    and an upper arm. The upper arm is thickened downwards until its last cell lies ``gap`` above the lower arm, and is
    narrower and shorter than the lower arm there, so that no edge of it is flush with one below. One body, CAD face 1."""
    box = box_mesh((3 * CELL, 2 * CELL, 3 * CELL), (3, 2, 3))
    centre = box.nodes[box.tets[:, :4]].mean(axis=1)
    kept = ~((centre[:, 2] > CELL) & (centre[:, 2] < 2 * CELL) & (centre[:, 0] > CELL))
    corners, tet4 = np.unique(box.tets[kept, :4], return_inverse=True)
    points = box.nodes[corners].copy()
    arm = points[:, 2] > 1.5 * CELL
    ramp, flat = (np.clip((points[:, 0] - first) / CELL, 0.0, 1.0) * arm for first in (CELL, 2 * CELL))
    points[:, 2] -= (3 * CELL - points[:, 2]) * ramp * (CELL - gap) / CELL
    points[:, 1] = CELL + (points[:, 1] - CELL) * (1.0 - 0.2 * ramp)
    points[:, 0] -= 0.13 * CELL * flat
    nodes, tets = tet4_to_tet10(points, tet4.reshape(-1, 4))
    tris, tri_tet, tri_local = boundary_tris(tets)
    mesh = Mesh(nodes=nodes, tets=tets.astype(np.int32), tet_body=np.ones(len(tets), np.int32), tris=tris, tri_face=np.ones(len(tris), np.int32),
                tri_tet=tri_tet, tri_local=tri_local)
    mesh.validate()
    return mesh


@pytest.mark.parametrize("scheme", SCHEMES)
def test_a_part_that_touches_itself_is_named_and_the_force_from_the_other_part_is_still_given(scheme):
    """A small block is thrown at 5 m/s onto the tip of the upper arm of a free clamp and knocks it onto the lower arm. The
    clamp touching itself is no force between two parts, and it cannot change the momentum of the clamp: what the clamp
    gains is what the block gave it."""
    mesh = join([clamp(), box_mesh((0.8 * CELL,) * 3, (2, 2, 2), origin=(1.9 * CELL, 0.6 * CELL, 3 * CELL + 1.0e-5))])
    materials, speed = {1: STEEL, 2: STEEL}, 5.0
    study = StudySpec(
        name="clamp", type="dynamic", materials=[MaterialAssignment(bodies=BodiesById(ids=[body]), material=STEEL) for body in (1, 2)],
        nonlinear=NonlinearOptions(large_deformation=False, plasticity=False), transient=TransientOptions(duration=5.0e-5, scheme="explicit"),
        solver=SolverOptions(precision="double", extra={"explicit_general_contact": True, "explicit_contact_scheme": scheme,
                                                        "explicit_initial_velocity": {"2": [0.0, 0.0, -speed]}}))
    result = run_explicit_study(mesh, study, materials)
    summary = result.summary["contact"]
    assert [row["name"] for row in summary["pairs"]] == ["general contact: body 1 and body 2"]
    row, own = summary["pairs"][0], summary["general"]["within"]
    assert len(own) == 1 and own[0]["bodies"] == [1] and own[0]["max_active"] >= 10  # measured: 17 nodes, 78 points
    assert own[0]["peak_force_sum"] > 0.5 * row["peak_force"] > 2.0e3  # measured: 6570 N against a blow of 8019 N (nodes)
    assert row["first_contact"] < own[0]["first_contact"] and own[0]["last_contact"] > row["last_contact"]  # the arm closes after the block arrives
    mass, velocity = lumped_mass(mesh, materials), result.steps[-1].node_fields["velocity"]
    body, block = (np.unique(mesh.tets[mesh.tet_body == b]) for b in (1, 2))
    impulse = np.array(row["impulse"])  # on the clamp from the block
    gained = (mass[body, None] * velocity[body]).sum(axis=0)
    lost = (mass[block, None] * (velocity[block] - [0.0, 0.0, -speed])).sum(axis=0)
    assert impulse[2] < -0.02 and row["last_contact"] < 2.0e-5  # the block has left again: about 1.5 times the 0.020 N s it came with
    # measured: 4.5e-16 of the impulse at most
    np.testing.assert_allclose(gained, impulse, rtol=0.0, atol=4.5e-15 * abs(impulse[2]))
    np.testing.assert_allclose(lost, -impulse, rtol=0.0, atol=4.5e-15 * abs(impulse[2]))
    said = [a.text for a in result.assumptions if "touched itself in general contact" in a.text]
    assert len(said) == 1 and said[0].startswith("Body 1 touched itself") and "in no force between two parts" in said[0]
    assert "A contact of a part with itself is in none of these forces" in summary["general"]["how_summed"]
    json.dumps(result.summary, allow_nan=False)


@pytest.mark.parametrize("scheme", SCHEMES)
def test_a_part_that_touches_itself_while_no_two_parts_meet_has_a_row_that_says_so(scheme):
    """A clamp held at its underside whose upper arm is thrown onto the lower one by gravity, and a block far away that
    nothing reaches. General contact was at work, within one part; between two parts there was no force, and the one row
    of general contact says both."""
    held = clamp()
    held.tri_face[(held.nodes[held.tris][:, :, 2] < 1e-12).all(axis=1)] = 2  # its underside is CAD face 2
    mesh = join([held, box_mesh((CELL,) * 3, (2, 2, 2), origin=(0.1, 0.0, 0.0))])  # the block has CAD faces 7 to 12
    study = StudySpec(
        name="shut", type="dynamic", materials=[MaterialAssignment(bodies=BodiesById(ids=[body]), material=STEEL) for body in (1, 2)],
        supports=[Fixed(faces=FacesById(ids=[2, 6 + BOTTOM]))], loads=[Gravity(acceleration=(0.0, 0.0, -3.0e5))],
        nonlinear=NonlinearOptions(large_deformation=False, plasticity=False), transient=TransientOptions(duration=6.0e-5, scheme="explicit"),
        solver=SolverOptions(precision="double", extra={"explicit_general_contact": True, "explicit_contact_scheme": scheme}))
    result = run_explicit_study(mesh, study, {1: STEEL, 2: STEEL})
    summary = result.summary["contact"]
    (row,) = summary["pairs"]
    assert row["name"] == "general contact: no two parts touched" and row["peak_force"] == 0.0 and row["first_contact"] is None
    assert row["note"].startswith("Body 1 touched itself in general contact") and "no force between two parts" in row["note"]
    (own,) = summary["general"]["within"]
    # measured: 21 nodes at most and 22,478 N when the sizes of their forces are added up; at points 78 and 20,930 N
    assert own["bodies"] == [1] and own["max_active"] >= 10 and own["peak_force_sum"] > 1.0e4
    made = check(result, "contact_made")
    assert made.status == "pass" and made.details["first_contact"] == {"general contact": own["first_contact"]} == {"general contact": summary["general"]["first_contact"]}
    assert set(result.summary["contact_history"]["pair_force"][-1][0]) == {0.0}


# ------------------------------------------------------------------------------------------ what is left to the pairs
def brief(study: StudySpec, duration: float = 2.0e-6) -> StudySpec:
    """The study cut down to a few steps, for what its set-up says."""
    return study.model_copy(update={"transient": study.transient.model_copy(update={"duration": duration})})


def test_what_general_contact_leaves_to_the_pairs_is_what_the_contact_set_up():
    every = Contact(kind="frictionless", faces_a=FacesById(ids=list(range(1, 7))), faces_b=FacesById(ids=list(range(7, 13))))
    # every outer face of two blocks in one pair: general contact still runs. Between the two it leaves all to the pair
    two = join([box_mesh((SIDE,) * 3, (2, 2, 2)), box_mesh((SIDE,) * 3, (2, 2, 2), origin=(0.0, 0.0, SIDE + 1.0e-5))])
    study = brief(stack_study("nodes", False, bodies=2)).model_copy(update={"contacts": [every]})
    assert supported(study) == (True, "")
    whole = run_explicit_study(two, study, {1: STEEL, 2: STEEL}).summary["contact"]["general"]
    assert whole["left_to_pairs"] == [{"contact": "contacts[0] (frictionless)", "faces": list(range(1, 7)), "not_against": [[2]]},
                                      {"contact": "contacts[0] (frictionless)", "faces": list(range(7, 13)), "not_against": [[1]]}]
    # a third block that no pair names is held against both by general contact: no two parts are without contact
    three = join([box_mesh((SIDE,) * 3, (2, 2, 2), origin=(0.0, 0.0, k * (SIDE + 1.0e-5))) for k in range(3)])
    result = run_explicit_study(three, brief(stack_study("nodes", False)).model_copy(update={"contacts": [every]}), {1: STEEL, 2: STEEL, 3: STEEL})
    assert "separate_parts" not in [c.name for c in result.checks] and result.summary["contact"]["general"]["parts"] == [[1], [2], [3]]
    # general contact limited to a body that no pair touches leaves nothing to the pairs, and the summary says that, not the pairs' faces
    limited = brief(stack_study("nodes", True, explicit_general_contact={"bodies": [3]}))
    result = run_explicit_study(stack(), limited, {1: STEEL, 2: STEEL, 3: STEEL})
    assert result.summary["contact"]["general"]["left_to_pairs"] == []
    assert any(a.text.startswith("No face of the contact pairs of the study lies in general contact") for a in result.assumptions)
    assert check(result, "separate_parts").details["without_contact"] == [[[1], [3]], [[2], [3]]]


# ------------------------------------------------------------------------------------------ what cannot be done
@pytest.mark.parametrize("named", [False, True])
def test_general_contact_for_a_body_the_mesh_does_not_have_is_refused_by_name(named):
    two = join([box_mesh((SIDE,) * 3, (2, 2, 2)), box_mesh((SIDE,) * 3, (2, 2, 2), origin=(0.0, 0.0, SIDE + 1.0e-5))])
    study = brief(stack_study("nodes", named, bodies=2, explicit_general_contact={"bodies": [2, 9]}))
    assert supported(study)[0]  # the study alone does not show it: the mesh does
    with pytest.raises(InputError) as refused:
        run_explicit_study(two, study, {1: STEEL, 2: STEEL})
    assert refused.value.code == "general_contact_no_such_body"
    assert "names body id(s) [9], which the mesh does not have: its bodies are [1, 2]" in refused.value.message
    assert "leave 'bodies' out" in refused.value.hint


def test_a_surface_on_more_parts_than_a_force_is_recorded_for_says_so(monkeypatch):
    two = join([box_mesh((SIDE,) * 3, (2, 2, 2)), box_mesh((SIDE,) * 3, (2, 2, 2), origin=(0.0, 0.0, SIDE + 1.0e-5))])
    base = stack_study("nodes", False).model_dump(mode="json") | {"materials": [
        {"bodies": {"by": "id", "ids": [body]}, "material": STEEL.model_dump(mode="json")} for body in (1, 2)]}
    # more parts than a force is recorded for: general contact runs, and its row says why it has no numbers
    monkeypatch.setattr(contact_module, "MAX_SPLIT_PARTS", 1)
    quick = StudySpec.model_validate(base | {"transient": base["transient"] | {"duration": 2.0e-6}})
    result = run_explicit_study(two, quick, {1: STEEL, 2: STEEL})
    row = result.summary["contact"]["pairs"][0]
    assert row["name"] == "general contact" and row["peak_force"] is None and row["impulse"] is None
    assert "lies on 2 parts, more than the 1" in row["why_no_force"] and "contact pair in study.contacts" in row["why_no_force"]
    assert set(result.summary["contact_history"]["pair_force"]) == {None} and result.steps[-1].meta["contact"]["pair_force"] is None
    assert result.summary["contact"]["general"]["why_no_force"] == row["why_no_force"]
    assert any("more than the 1" in a.text for a in result.assumptions)
