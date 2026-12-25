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
from test_contact_support import Particles, body_nodes, face_nodes, merge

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

    # the pair named and general contact on the other faces: the pair carries as it does alone, general contact nothing,
    # and no node of the pair's faces is tested in general contact
    rest = [face for face in faces if face not in (TOP, 6 + BOTTOM)]
    contact, both, node = look([pair, SurfacePair(rest, left_out=(TOP, 6 + BOTTOM))])
    assert np.array_equal(both["pair_force"][0], named["pair_force"][0]) and both["active"] == 74
    assert not both["part_force"].any() and not both["part_active"].any() and not both["pair_force"][1].any()
    assert not np.isin(node[contact.s_pair.numpy() == 1], touching).any()
    assert np.isin(look([pair, SurfacePair(rest)])[2], touching).sum() == 74 + 40  # without left_out the rim nodes are in both
    with pytest.raises(InputError, match="left_out is for one surface against itself"):
        law(mesh, [SurfacePair([TOP], [6 + BOTTOM], left_out=(1,))])

    # contact at points: the same points carry in general contact as in the named pair
    assert look([pair], "points")[1]["active"] == 312 == look([SurfacePair(faces)], "points")[1]["part_active"][0]


def test_a_surface_that_has_no_two_parts_or_too_many_says_why_it_gives_no_force_between_parts(monkeypatch):
    single = box_mesh((SIDE,) * 3, (2, 2, 2))
    contact = law(single, [SurfacePair(exterior_faces(single))]).contact
    assert contact.report.self_surfaces == [{"pair": 0, "n_parts": 1, "parts": [], "why_not": contact.report.self_surfaces[0]["why_not"]}]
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


def stack_study(scheme: str, named: bool, **extra) -> StudySpec:
    """The stack under gravity, damped by mass until it rests; general contact everywhere, with or without the two flush
    faces named as a contact pair."""
    return StudySpec(
        name="stack", type="dynamic", materials=[MaterialAssignment(bodies=BodiesById(ids=[body]), material=STEEL) for body in (1, 2, 3)],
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
    # the named pair: on the lower block from the middle one, which carries the small one too. Measured: 5.3e-8 of the
    # weight off with contact at nodes, 5.2e-11 at points; sideways 5.9e-6 and 5.7e-7 of it (nothing holds the block sideways
    # but the damping, so that dies out slowly).
    assert at_rest[0, 2] == pytest.approx(-(middle + small), rel=5.0e-7) and np.abs(at_rest[0, :2]).max() < 6.0e-5 * (middle + small)
    # general contact: on the middle block from the small one. Measured: 4.3e-7 and 1.4e-10 of its weight off; sideways 7.6e-7 and 9.3e-7.
    assert at_rest[1, 2] == pytest.approx(-small, rel=5.0e-6) and np.abs(at_rest[1, :2]).max() < 1.0e-5 * small
    assert result.steps[-1].meta["contact"]["pair_force"] == result.summary["contact_history"]["pair_force"][-1]
    assert np.array(result.summary["contact_history"]["pair_impulse"]).shape[1:] == (2, 3)
    # between the two flush blocks general contact carries nothing: their faces are the pair's, and it says so
    whole = summary["general"]
    assert whole["faces_in_pairs"] == [TOP, 6 + BOTTOM] and whole["parts"] == [[1], [2], [3]] and whole["within"] == []
    assert ("node" if scheme == "nodes" else "contact point") in whole["how_summed"] and whole["why_no_force"] is None
    said = " ".join(a.text for a in result.assumptions)
    assert "every outer face that no contact pair names" in said and f"(CAD faces [{TOP}, {6 + BOTTOM}]) are not part of general contact" in said
    assert "force on the first-named part from the second" in said and "passes through it" in said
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
    assert "Name the touching faces as contact pairs" in flush.message and "general contact goes on acting on every face that no pair names" in flush.message
    # the rim nodes carry nothing, so the blocks sink deeper into each other (measured: 8.37e-8 m against 4.34e-8 m, 1.93 times)
    depth = alone.summary["contact"]["max_penetration"] / beside.summary["contact"]["max_penetration"]
    assert 1.5 < depth < 2.5
    assert alone.summary["contact"]["general"]["faces_in_pairs"] == []


def test_a_node_on_the_border_of_a_named_face_must_be_left_to_its_pair():
    """A steel block on a softer one of the same outline, the pair of their faces named and general contact on the rest.
    The soft block bulges under the weight, and a rim node of the steel block, tested against the side faces of the soft
    one as well, is found behind them: part of the weight then goes through the side faces. ``left_out`` takes those nodes
    out of general contact."""
    mesh = join([box_mesh((SIDE,) * 3, (2, 2, 2)), box_mesh((SIDE,) * 3, (3, 3, 3), origin=(0.0, 0.0, SIDE))])
    materials = {1: SOFT, 2: STEEL}
    weight = float(lumped_mass(mesh, materials)[body_nodes(mesh, 2)].sum() * G)
    held = np.unique(mesh.tris[mesh.tri_face == BOTTOM])
    rest = tuple(face for face in exterior_faces(mesh) if face not in (TOP, 6 + BOTTOM))

    def at_rest(left_out):
        setup = ContactSetup(pairs=(SurfacePair((TOP,), (6 + BOTTOM,)), SurfacePair(rest, left_out=left_out)))
        result = run_explicit(mesh, materials, duration=5.0e-4, fixed_dofs=(3 * held[:, None] + np.arange(3)).ravel(), output_interval=5.0e-4,
                              dtype="float64", contact=setup, options=ExplicitOptions(mass_damping=5.0e4, body_acceleration=(0.0, 0.0, -G),
                                                                                       energy_interval=5.0e-4 / 40))
        return result.contact["pair_force"][-1, 0], result.contact["parts"]["force"], result.contact["parts"]["active"]

    named, between, active = at_rest((TOP, 6 + BOTTOM))
    # measured after 5e-4 s: 2.6e-4 of the weight off (the steel block still creeps sideways on the bulged face)
    assert named[2] == pytest.approx(-weight, rel=2.6e-3) and not between.any() and not active.any()
    named, between, active = at_rest(())
    # measured: 24 rim nodes behind the side faces, which carry 27.8 N of the 624 N; the pair then shows 4.4 % too much
    assert active.max() == 24 and between[-1, 0, 2] > 0.02 * weight and -named[2] > 1.02 * weight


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
    np.testing.assert_allclose(gained, impulse, rtol=0.0, atol=1.0e-14 * abs(impulse[2]))
    np.testing.assert_allclose(lost, -impulse, rtol=0.0, atol=1.0e-14 * abs(impulse[2]))
    said = [a.text for a in result.assumptions if "touched itself in general contact" in a.text]
    assert len(said) == 1 and said[0].startswith("Body 1 touched itself") and "in no force between two parts" in said[0]
    assert "A contact of a part with itself is in none of these forces" in summary["general"]["how_summed"]
    json.dumps(result.summary, allow_nan=False)


# ------------------------------------------------------------------------------------------ what cannot be done
def test_general_contact_with_every_face_in_a_pair_and_a_surface_on_one_part_say_so(monkeypatch):
    two = join([box_mesh((SIDE,) * 3, (2, 2, 2)), box_mesh((SIDE,) * 3, (2, 2, 2), origin=(0.0, 0.0, SIDE + 1.0e-5))])
    base = stack_study("nodes", False).model_dump(mode="json") | {"materials": [
        {"bodies": {"by": "id", "ids": [body]}, "material": STEEL.model_dump(mode="json")} for body in (1, 2)]}
    every = [{"kind": "frictionless", "faces_a": {"by": "id", "ids": list(range(1, 7))}, "faces_b": {"by": "id", "ids": list(range(7, 13))}}]
    study = StudySpec.model_validate(base | {"contacts": every})
    assert supported(study)[0]  # the study alone does not show it: the mesh does
    with pytest.raises(InputError) as refused:
        run_explicit_study(two, study, {1: STEEL, 2: STEEL})
    assert refused.value.code == "general_contact_no_faces" and "has no face left to act on" in refused.value.message
    assert "leave general contact out" in refused.value.hint
    # a part with every face in a pair is in no general contact: what it can pass through is named
    three = join([box_mesh((SIDE,) * 3, (2, 2, 2), origin=(0.0, 0.0, k * (SIDE + 1.0e-5))) for k in range(3)])
    lone = StudySpec.model_validate(base | {"transient": base["transient"] | {"duration": 2.0e-6}, "contacts": every, "materials": [
        {"bodies": {"by": "id", "ids": [body]}, "material": STEEL.model_dump(mode="json")} for body in (1, 2, 3)]})
    apart = next(c for c in run_explicit_study(three, lone, {1: STEEL, 2: STEEL, 3: STEEL}).checks if c.name == "separate_parts")
    assert apart.status == "warn" and apart.details["without_contact"] == [[[1], [3]], [[2], [3]]]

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
