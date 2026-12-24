"""Which facets a node is held against: edges, coarse meshes, one surface over several bodies, overlaps at the start."""

import numpy as np
import pytest
from test_contact_support import Particles, body_nodes, face_nodes, merge, placed, rotation, steel, two_boxes

from fea.core.errors import InputError
from fea.core.mesh import Mesh
from fea.core.testing import box_mesh
from fea.explicit.contact import ContactOptions, RigidWall, SurfacePair, build_contact
from fea.explicit.contact_surface import exterior_faces

SIDE = 0.02
A_BOTTOM, B_TOP = 5, 12
ALLOW = ContactOptions(initial_penetration="allow")


def test_a_node_above_a_body_is_not_taken_as_behind_its_side_face():
    # A coarse box under a finer one, or an edge or a corner over a face: every contact is as deep as the overlap, never as deep
    # as the distance to a side face of the coarse box, whose cut-off reaches further.
    rng = np.random.default_rng(3)
    for trial in range(12):
        na, nb = (int(n) for n in rng.integers(1, 4, 2))
        dx, dy = rng.uniform(0.0, 0.4 * SIDE, 2)
        turn = (np.eye(3), rotation("x", np.pi / 4), rotation("x", 0.04) @ rotation("y", 0.03))[trial % 3]
        for part in (0.002, 0.2, 0.8):
            depth = part * 0.5 * SIDE / max(na, nb)
            upper = placed(box_mesh((SIDE,) * 3, (na,) * 3), turn)
            upper = placed(upper, shift=(dx, dy, SIDE - depth - upper.nodes[:, 2].min()))
            mesh = merge([upper, box_mesh((1.6 * SIDE, 1.6 * SIDE, SIDE), (nb,) * 3)])
            faces = exterior_faces(mesh)
            p = Particles(mesh, pairs=[SurfacePair(faces[:6], faces[6:])], options=ALLOW)
            seen = p.contact.record()
            assert 0 < seen["active"] and seen["max_penetration"] <= 1.05 * depth


@pytest.mark.parametrize("divisions", [(2, 2, 2), (4, 4, 1), (3, 3, 6)])
def test_the_candidate_lists_hold_on_coarse_bodies_in_general_contact(divisions):
    mesh = merge([box_mesh((SIDE,) * 3, divisions, origin=(0.0, 0.0, z)) for z in (0.0, SIDE + 1.0e-4, 2.0 * SIDE + 1.0e-2)])
    p = Particles(mesh, pairs=[SurfacePair(exterior_faces(mesh))])
    longest = (p.contact.cand.numpy()[: p.contact.ns] != -1).sum(axis=1).max()
    assert p.contact.record()["missed"] == 0
    assert longest <= ContactOptions().max_candidates // 2


def test_a_deep_overlap_in_general_contact_is_found_with_body_and_face():
    # one closed surface over three bodies; the top one is sunk into the middle one by more than the cut-off depth
    sunk = 0.35 * SIDE
    mesh = merge([box_mesh((2 * SIDE, 2 * SIDE, SIDE), (4, 4, 2)), box_mesh((2 * SIDE, 2 * SIDE, SIDE), (4, 4, 2), origin=(0.0, 0.0, 1.5 * SIDE)),
                  box_mesh((SIDE,) * 3, (2, 2, 2), origin=(0.45 * SIDE, 0.55 * SIDE, 2.5 * SIDE - sunk))])
    with pytest.raises(InputError) as caught:
        Particles(mesh, pairs=[SurfacePair(exterior_faces(mesh))])
    details = caught.value.details
    assert caught.value.code == "initial_penetration"
    assert details["max_depth"] == pytest.approx(sunk, rel=1e-6)
    assert "body 2" in details["worst"][0]["against"] and "CAD face 12" in details["worst"][0]["against"]
    assert details["worst"][0]["node"] in body_nodes(mesh, 3)


def test_flush_edges_carry_in_a_named_pair_and_not_in_general_contact():
    # A limit of the method: with equal footprints the edge nodes of the upper box lie exactly on the side faces of the lower one.
    depth = 1.0e-6
    mesh = two_boxes((SIDE,) * 3, (2, 2, 2), (0.0, 0.0, SIDE - depth), (SIDE,) * 3, (2, 2, 2), (0.0, 0.0, 0.0))
    named = Particles(mesh, pairs=[SurfacePair([A_BOTTOM], [B_TOP])], options=ALLOW)
    general = Particles(mesh, pairs=[SurfacePair(exterior_faces(mesh))], options=ALLOW)
    assert named.contact.record()["active"] == 50  # all 25 nodes of each face
    assert general.contact.record()["active"] == 18  # the 9 inside each face


# -------------------------------------------------------------------------------- closely fitting curved faces
RADIUS, CELLS = 0.01, 6
SAG = (0.5 * np.radians(60.0) * RADIUS / CELLS) ** 2 / (8.0 * RADIUS)


def sector(r0, r1, offset=0.0, z=(0.0, 0.004)):
    """60 degrees of a ring r0..r1 with every node on a true cylinder (CAD face 1 is r0, 2 is r1), turned by ``offset`` cells."""
    box = box_mesh((1.0, 1.0, 1.0), (3, CELLS, 2))
    r, angle = r0 + (r1 - r0) * box.nodes[:, 0], np.radians(60.0) * (box.nodes[:, 1] + offset / CELLS)
    nodes = np.column_stack([r * np.cos(angle), r * np.sin(angle), z[0] + (z[1] - z[0]) * box.nodes[:, 2]])
    return Mesh(nodes=nodes, tets=box.tets, tet_body=box.tet_body, tris=box.tris, tri_face=box.tri_face, tri_tet=box.tri_tet, tri_local=box.tri_local)


def pin_in_hole(clearance, **options):
    mesh = merge([sector(0.5 * RADIUS, RADIUS), sector(RADIUS + clearance, 1.5 * RADIUS, 0.25, z=(-0.0005, 0.0045))])
    return build_contact(mesh, {1: steel(), 2: steel()}, pairs=[SurfacePair([2], [7])], device="cpu", dtype="float64", stable_dt=1.0e-8,
                         options=ContactOptions(**options))


def test_flat_facets_put_a_fitting_pin_inside_its_hole_by_their_sag():
    contact = pin_in_hole(0.0, initial_penetration="allow", initial_penetration_tolerance=0.0)
    assert contact.report.initial_penetration_max == pytest.approx(SAG, rel=1e-3)
    assert pin_in_hole(1.01 * SAG, initial_penetration="allow", initial_penetration_tolerance=0.0).report.initial_penetration_max == 0.0


def test_a_pin_within_the_sag_starts_without_force_and_a_real_overlap_is_refused():
    contact = pin_in_hole(0.0)
    assert contact.report.faceting_count > 0 and contact.report.faceting_max == pytest.approx(SAG, rel=1e-3)
    assert contact.report.initial_penetration_count == 0
    assert np.abs(contact.force.numpy()).max() == 0.0 and contact.record()["penalty"] == 0.0
    assert any("curved face" in note for note in contact.report.notes)
    with pytest.raises(InputError) as caught:
        pin_in_hole(-1.05 * SAG)
    assert caught.value.code == "initial_penetration"


# -------------------------------------------------------------------------------------------- impulse
def test_the_wall_impulse_is_the_momentum_the_bodies_gained():
    mesh = box_mesh((SIDE,) * 3, (2, 2, 2), origin=(0.0, 0.0, 1.0e-6))
    v0 = np.tile((3.0, 0.0, -10.0), (mesh.n_nodes, 1))
    p = Particles(mesh, walls=[RigidWall((0.0, 0.0, 0.0), (0.0, 0.0, 1.0), friction=0.2)], velocity=v0)
    p.run(0.9 * p.contact.limit_dt(p.stable_dt), 60)
    gained = (p.mass[:, None] * (p.velocities() - v0)).sum(axis=0)
    impulse = p.contact.record()["wall_impulse"][0]
    # the force of the last step has acted for half a step only
    last = 0.5 * p.scal.numpy()[1] * p.forces().sum(axis=0)
    np.testing.assert_allclose(np.abs(impulse), np.abs(gained + last), rtol=1e-9, atol=1e-9 * np.abs(gained).max())
    assert gained[2] > 0.0 and len(face_nodes(mesh, 5)) == 25
