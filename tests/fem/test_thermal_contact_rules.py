"""What counts as touching: the rules that decide where two meshes that share no nodes lie against each other.

``fea.fem.thermal_contact`` takes two faces as touching where they face each other within 60 degrees of opposed and
the one lies in front of the other, along the normal, by less than a tenth of the element size, or behind it by no
more than two meshes of one surface overlap; the nearer of two surfaces is the partner. Each of those limits is held
from both sides here, on flat faces, on faces with a round rim and on cylinders. The figures in the comments and
docstrings were measured on these meshes.
"""

import math

import numpy as np
import pytest
from stacked_blocks import X1, Z0, Z1, contact, face, faces, join, material, nodes_of, reshaped, stack, study

from fea.core.errors import InputError
from fea.core.mesh import TET_EDGES, TET_FACES, Mesh, boundary_tris
from fea.core.testing import box_mesh
from fea.fem import thermal as th
from fea.fem import thermal_contact as tc

WIDTH, LOWER, UPPER = 0.05, 0.02, 0.03  # m
COARSE, FINE = (3, 3, 2), (4, 5, 3)
COARSE_SIZE = WIDTH / 3.0  # m; the size of a coarse triangle (the root of twice its area): its leg
FINE_SIZE = math.sqrt((WIDTH / 4.0) * (WIDTH / 5.0))  # m; the same for a fine one
K_LOWER, K_UPPER = 50.0, 20.0  # W/(m K)
T_FIXED, FLUX, CONDUCTANCE = 300.0, 2.0e4, 5000.0  # K, W/m^2, W/(m^2 K)
MATERIALS = {1: material(K_LOWER), 2: material(K_UPPER)}
JOINT = (face(1, Z1), face(2, Z0))  # the top of the lower block and the bottom of the upper one

# Limits, each with what was measured.
ROUND_OFF = 1e-13  # relative, and no absolute limit beside it; areas, shares and distances that are exact in theory: measured up to 3.2e-14
EXACT_HEAT = 1e-11  # relative; jumps and rises of a uniform flux, through a linear solve: measured up to 8.1e-13


def lifted(gap: float, lower=COARSE, upper=FINE, heights=(LOWER, UPPER)):
    """Two blocks meshed apart, the upper one ``gap`` above the top of the lower one (negative: sunk into it)."""
    return join([box_mesh((WIDTH, WIDTH, heights[0]), lower), box_mesh((WIDTH, WIDTH, heights[1]), upper, origin=(0.0, 0.0, heights[0] + gap))])


def between(mesh, a: int = JOINT[0], b: int = JOINT[1]) -> tc.Interface:
    return tc.find_interface(mesh, [a], [b])


def through(mesh, contacts, materials=MATERIALS, top: int = face(2, Z1)):
    """A uniform flux into ``top``, the bottom of the lowest block held: system and temperatures."""
    spec = study([{"kind": "fixed_temperature", "faces": faces(face(1, Z0)), "temperature": T_FIXED},
                  {"kind": "heat_flux", "faces": faces(top), "flux": FLUX}], contacts)
    system = th.assemble_thermal(mesh, spec, materials)
    return system, th.solve_steady(system)


# ------------------------------------------------------------------ how far apart
def test_faces_touch_up_to_a_tenth_of_the_larger_triangle_and_no_further():
    """The upper block lifted off the lower one. At 0.09 of the size of the coarse triangles all of both faces still
    count as touching (shares 1 to 3e-16), at 0.11 nothing does. The size that counts is that of the larger triangle of
    a pair: 0.09 of the coarse size is 0.134 of the fine one, and fine on coarse touches there while fine on fine does
    not; fine on fine touches up to 0.09 of its own size."""
    near, far = between(lifted(0.09 * COARSE_SIZE)), between(lifted(0.11 * COARSE_SIZE))
    assert (near.share_a, near.share_b) == pytest.approx((1.0, 1.0), rel=ROUND_OFF, abs=0.0) and near.left_out == 0.0
    assert far.area == 0.0 and far.left_out == pytest.approx(WIDTH**2, rel=ROUND_OFF, abs=0.0)  # cut, and left out by the rule
    assert far.nearest_left_out == pytest.approx(0.11 * COARSE_SIZE, rel=ROUND_OFF, abs=0.0)
    assert between(lifted(0.09 * COARSE_SIZE, FINE, FINE)).area == 0.0
    own = between(lifted(0.09 * FINE_SIZE, FINE, FINE))
    assert (own.share_a, own.share_b) == pytest.approx((1.0, 1.0), rel=ROUND_OFF, abs=0.0)
    assert between(lifted(0.11 * FINE_SIZE, FINE, FINE)).area == 0.0


def test_a_face_that_lies_behind_touches_only_as_far_as_two_meshes_overlap():
    """The upper block sunk into the lower one. Behind, the limit is the same tenth of the triangle size (0.09 touches,
    0.11 does not) and also half the depth of the elements at the two faces: two sheets 1 mm thick, one element
    through, touch when they overlap by 0.4 mm and not by 0.6 mm, although both are far below a tenth of their 16.7 mm
    triangles. That second limit is what keeps the two faces of a thin sheet apart. The depth that counts is that of the
    shallower of the two sides, whichever it is: a sheet of 1 mm against one of 3 mm touches at 0.4 mm of overlap and
    not at 1 mm, which is less than half the depth of the deeper one."""
    near, far = between(lifted(-0.09 * COARSE_SIZE)), between(lifted(-0.11 * COARSE_SIZE))
    assert (near.share_a, near.share_b) == pytest.approx((1.0, 1.0), rel=ROUND_OFF, abs=0.0) and far.area == 0.0
    thin = dict(lower=(3, 3, 1), upper=(4, 5, 1), heights=(0.001, 0.001))
    near, far = between(lifted(-0.4e-3, **thin)), between(lifted(-0.6e-3, **thin))
    assert (near.share_a, near.share_b) == pytest.approx((1.0, 1.0), rel=ROUND_OFF, abs=0.0)
    assert far.area == 0.0 and far.left_out == pytest.approx(WIDTH**2, rel=ROUND_OFF, abs=0.0)
    for heights in ((0.001, 0.003), (0.003, 0.001)):
        unlike = dict(lower=(3, 3, 1), upper=(4, 5, 1), heights=heights)
        near, far = between(lifted(-0.4e-3, **unlike)), between(lifted(-1.0e-3, **unlike))
        assert (near.share_a, near.share_b) == pytest.approx((1.0, 1.0), rel=ROUND_OFF, abs=0.0)  # measured to 3.3e-16
        assert far.area == 0.0 and far.left_out == pytest.approx(WIDTH**2, rel=ROUND_OFF, abs=0.0)  # measured to 2.0e-15


def test_a_gap_that_counts_as_touching_is_stated_and_warned_of():
    """Whether a real gap counts as touching depends on the element size, so what was found is said. With the blocks
    1.5 mm apart (0.09 of the coarse size) the contact conducts over all of both faces; its record, its statement and the
    check give the 1.5 mm, and the check warns. Without a contact the check on the parts names the pair with its
    distance. Faces that touch are stated with no distance and no warning; 0.11 of the size apart, the contact is
    refused with the distance that was seen."""
    mesh = lifted(0.09 * COARSE_SIZE)
    system, T = through(mesh, [contact(*JOINT, conductance=CONDUCTANCE)])
    row = system.contacts[0].record(T)
    assert row["largest_gap"] == pytest.approx(1.5e-3, rel=ROUND_OFF, abs=0.0) and row["largest_gap_share"] == pytest.approx(0.09, rel=ROUND_OFF, abs=0.0)
    assert row["gap_limit_share"] == 0.1 and row["left_out"] == 0.0 and row["screened"] == 0.0
    words = "the largest distance found between them is 1.5 mm, 9 % of an element size"
    assert words in tc.statement(system.contacts[0])
    check = tc.contact_check(system.contacts, T)
    assert check.status == "warn" and words in check.message
    assert "The faces are apart where they count as touching: contacts[0] (up to 1.5 mm)" in check.message
    assert "closer than 0.1 of an element size, measured along the normal" in check.message
    loose = tc.parts_check(mesh, [])
    assert "face 6 and face 11 (25 cm^2, up to 1.5 mm apart)" in loose.message and "depends on the element size" in loose.message
    pair, = loose.details["touching_without_contact"]
    assert pair["largest_gap"] == pytest.approx(1.5e-3, rel=ROUND_OFF, abs=0.0) and loose.details["gap_limit_share"] == 0.1

    system, T = through(lifted(0.0), [contact(*JOINT, conductance=CONDUCTANCE)])
    check = tc.contact_check(system.contacts, T)
    assert check.status == "pass" and "no distance between them was found" in check.message
    assert "no distance between them was found" in tc.statement(system.contacts[0])
    assert "apart" not in tc.parts_check(lifted(0.0), []).message

    with pytest.raises(InputError, match="at least 1.83 mm apart") as e:
        through(lifted(0.11 * COARSE_SIZE), [contact(*JOINT, conductance=CONDUCTANCE)])
    assert e.value.code == "contact_faces_apart"


# ------------------------------------------------------------------ at what angle
def tilted(degrees: float):
    """The two blocks with the upper one turned about the edge ``y = 0`` of the interface, so that the two faces make
    that angle and meet along the edge."""
    angle = math.radians(degrees)
    mesh = lifted(0.0)
    upper = np.isin(np.arange(mesh.n_nodes), nodes_of(mesh, 2))

    def move(x: np.ndarray) -> np.ndarray:
        y, z = x[:, 1], x[:, 2] - LOWER
        turned = np.column_stack([x[:, 0], y * math.cos(angle) - z * math.sin(angle), LOWER + y * math.sin(angle) + z * math.cos(angle)])
        return np.where(upper[:, None], turned, x)

    return reshaped(mesh, move)


def test_faces_touch_only_within_sixty_degrees_of_opposed():
    """Two faces that meet along an edge at an angle. At 59 degrees they count as facing each other, and the strip
    along the edge where they are closer than a tenth of the element size conducts: 0.67 cm^2 of the 25 (the points
    of the integration rule are sorted, so the strip is not cut exactly). The rest was cut and left out for its
    distance: the record gives it (5.9 cm^2) and the check warns. At 61 degrees they do not face each other, and
    nothing is looked at."""
    near, far = between(tilted(59.0)), between(tilted(61.0))
    strip = WIDTH * 0.1 * COARSE_SIZE / math.tan(math.radians(59.0))  # 0.50 cm^2 where the gap is exactly a tenth
    assert 1.0 * strip < near.area < 1.5 * strip  # measured 1.35
    assert far.area == 0.0 and far.left_out == 0.0
    system, T = through(tilted(59.0), [contact(*JOINT, conductance=CONDUCTANCE)])
    row = system.contacts[0].record(T)
    assert 5.0e-4 < row["left_out"] < 6.5e-4  # m^2; measured 5.89e-4
    check = tc.contact_check(system.contacts, T)
    assert check.status == "warn" and "lies too far from it to count as touching, and passes no heat: 5.887 cm^2 of contacts[0]" in check.message


# ------------------------------------------------------------------ which of two surfaces
def test_the_nearer_part_is_the_partner_and_a_contact_through_it_is_refused():
    """A pad 1 mm thick (k = 1 W/(m K)) between two blocks, each of the three with its own mesh. The blocks are 1 mm
    apart, closer than a tenth of their 16.7 mm triangles, but the pad lies between them: each block touches the pad
    over all 25 cm^2 (to 2.7e-15) and the blocks do not touch each other; all of that area is found behind the pad.

    With the two contacts that are there, the top rises by the 40 K of three slabs in series and the two jumps of
    perfect contact, and each jump is a 250th of the 20 K across the pad, which is one element thick (measured: 8e-13
    and 1e-13 off). The check on the parts has nothing to warn of, and a contact from block to block is refused by name:
    it would let the heat pass the pad by (20 K instead of 40)."""
    thickness, k_block, k_pad = 0.001, 50.0, 1.0
    mesh = join([box_mesh((WIDTH, WIDTH, LOWER), (3, 3, 2)), box_mesh((WIDTH, WIDTH, thickness), (10, 10, 1), origin=(0.0, 0.0, LOWER)),
                 box_mesh((WIDTH, WIDTH, UPPER), (3, 4, 2), origin=(0.0, 0.0, LOWER + thickness))])
    materials = {1: material(k_block), 2: material(k_pad), 3: material(k_block)}
    block_top, pad_bottom, pad_top, block_bottom = face(1, Z1), face(2, Z0), face(2, Z1), face(3, Z0)

    _, pairs, _ = tc.touching_shares(mesh, tc.separate_groups(mesh)[1][mesh.tri_tet])
    assert sorted(pairs) == [(block_top, pad_bottom), (pad_top, block_bottom)]
    assert list(pairs.values()) == pytest.approx([WIDTH**2, WIDTH**2], rel=ROUND_OFF, abs=0.0)
    past = between(mesh, block_top, block_bottom)
    assert past.area == 0.0 and past.left_out == 0.0
    assert (past.screened_a, past.screened_b) == pytest.approx((WIDTH**2, WIDTH**2), rel=ROUND_OFF, abs=0.0)

    right = [contact(block_top, pad_bottom), contact(pad_top, block_bottom)]
    system, T = through(mesh, right, materials, top=face(3, Z1))
    across_pad = T[mesh.face_nodes([pad_top])].mean() - T[mesh.face_nodes([pad_bottom])].mean()
    jumps = [row["temperature_b"] - row["temperature_a"] for row in tc.contact_records(system.contacts, T)]
    assert across_pad == pytest.approx(FLUX * thickness / k_pad, rel=EXACT_HEAT, abs=0.0)  # 20 K
    assert jumps == pytest.approx([across_pad / tc.PERFECT_CONTACT_FACTOR] * 2, rel=EXACT_HEAT, abs=0.0)  # 0.08 K each
    rise = FLUX * (LOWER / k_block + thickness / k_pad + UPPER / k_block)  # 40 K
    assert T[mesh.face_nodes([face(3, Z1)])] - T_FIXED == pytest.approx(rise + sum(jumps), rel=EXACT_HEAT, abs=0.0)
    parts = tc.parts_check(mesh, system.contacts)
    assert parts.status == "pass" and parts.details["touching_without_contact"] == []
    assert tc.contact_check(system.contacts, T).status == "pass"

    by_the_pad = contact(block_top, block_bottom)
    with pytest.raises(InputError, match="another part lies between them over all of that area") as e:
        through(mesh, [*right, by_the_pad], materials, top=face(3, Z1))
    assert e.value.code == "contact_faces_covered" and "contact 2" in e.value.message and "contacts[2]" in e.value.hint
    asked = study([], [by_the_pad]).contacts[0]
    assert tc.contact_refusal(asked, mesh) is None and tc.contact_refusal(asked, mesh, touching=True)[0] == "contact_faces_covered"


#: A coarse block, a thin part on it and a fine block over that: the cells of the coarse block, the thickness of the
#: thin part (m), its cells, and how far the fine block is above the coarse one (m).
BETWEEN = {
    # a pad of 0.5 mm on 16.7 mm triangles; the fine block 0.5 mm above the pad, 1 mm above the coarse block
    "pad": ((3, 3, 2), 0.0005, (20, 20, 1), 0.001),
    # a sheet of 0.05 mm on one 50 mm element; the fine block 4.45 mm above the sheet, 4.5 mm above the coarse block
    "sheet": ((1, 1, 1), 0.00005, (17, 23, 1), 0.0045),
}


@pytest.mark.parametrize("case", sorted(BETWEEN))
def test_a_part_between_two_faces_hides_them_from_both_sides_whatever_their_element_sizes(case, monkeypatch):
    """A coarse block, a thin part that lies on it, and a block on 2.5 mm triangles above the thin part with air
    between. The fine block is within a tenth of the coarse triangles of the coarse block, so those two count as
    touching by distance; the thin part is not within a tenth of the fine triangles of the fine block, so those two do
    not. The thin part is nearer all the same, and it hides the two blocks from each other seen from either: no area,
    all 25 cm^2 behind a nearer part on both sides (to 2e-15), and the contact is refused by name in either order.

    When only a part that itself counted as touching could hide, the coarse block saw the pad and the fine block saw
    through it: one side found 25 cm^2 and the other none, and the contact was taken with half its area. The sheet is
    farther from the fine block than the search goes by the size of those two, so what lies over a triangle is
    searched up to the distance at which it can touch a larger one; without that the fine block sees the coarse one
    over all 25 cm^2."""
    coarse, thickness, cells, above = BETWEEN[case]
    mesh = join([box_mesh((WIDTH, WIDTH, LOWER), coarse), box_mesh((WIDTH, WIDTH, thickness), cells, origin=(0.0, 0.0, LOWER)),
                 box_mesh((WIDTH, WIDTH, 0.01), (20, 20, 2), origin=(0.0, 0.0, LOWER + above))])
    coarse_top, under_thin, fine_bottom = face(1, Z1), face(2, Z0), face(3, Z0)
    materials = {1: material(K_LOWER), 2: material(K_LAYER), 3: material(K_LOWER)}
    for a, b in ((coarse_top, fine_bottom), (fine_bottom, coarse_top)):
        found = between(mesh, a, b)
        assert found.area == 0.0 and not found.touches and found.left_out == 0.0 and len(found.links) == 0
        assert (found.screened_a, found.screened_b) == pytest.approx((WIDTH**2, WIDTH**2), rel=ROUND_OFF, abs=0.0)
        with pytest.raises(InputError, match="another part lies between them over all of that area") as e:
            through(mesh, [contact(a, b, conductance=CONDUCTANCE)], materials, top=face(3, Z1))
        assert e.value.code == "contact_faces_covered"
    _, pairs, _ = tc.touching_shares(mesh, tc.separate_groups(mesh)[1][mesh.tri_tet])
    assert sorted(pairs) == [(coarse_top, under_thin)]  # the thin part and the fine block are apart by their own sizes
    assert pairs[coarse_top, under_thin] == pytest.approx(WIDTH**2, rel=ROUND_OFF, abs=0.0)  # measured 3.2e-14 off

    def nothing_more(a, b, classes, wide, front):
        return np.zeros(0, dtype=np.int64), np.zeros(0, dtype=np.int64)

    monkeypatch.setattr(tc, "_farther", nothing_more)
    seen = between(mesh, coarse_top, fine_bottom)
    if case == "sheet":  # the search by the sizes of the two alone does not reach the sheet from the fine block
        assert seen.matched_a == 0.0 and seen.matched_b == pytest.approx(WIDTH**2, rel=ROUND_OFF, abs=0.0) and not seen.touches
    else:
        assert seen.matched_a == seen.matched_b == 0.0


BASE, LAYER, K_LAYER = 0.003, 0.001, 1.0  # m, m, W/(m K)
ON_THE_BASE, UNDER_THE_LAYER = 13, 14  # the face between base and layer, as the base has it and as the layer has it


def with_a_layer(listed: int) -> Mesh:
    """A base 3 mm thick with a layer of 1 mm on it that shares its nodes (bodies 1 and 2: one box mesh, four elements
    through), and a block with a mesh of its own on the layer (body 3). The face between base and layer is in the
    mesh ``listed`` times: once, on the base, as a face glued in the CAD file is, or twice, once per side, as a
    conformal interface is. Faces 1 to 6 are the box of base and layer (5 its bottom, 6 its top), 7 to 12 the block."""
    lower = box_mesh((WIDTH, WIDTH, BASE + LAYER), (3, 3, 4))
    body = np.where(lower.nodes[lower.tets[:, :4]].mean(axis=1)[:, 2] < BASE, 1, 2).astype(np.int32)
    inner = [], [], [], []
    for which, face_id in ((1, ON_THE_BASE), (2, UNDER_THE_LAYER))[:listed]:
        own = np.flatnonzero(body == which)
        tris, tri_tet, tri_local = boundary_tris(lower.tets[own])
        between_them = np.abs(lower.nodes[tris[:, :3], 2] - BASE).max(axis=1) < 1e-9
        for rows, more in zip(inner, (tris[between_them], np.full(int(between_them.sum()), face_id), own[tri_tet[between_them]],
                                      tri_local[between_them]), strict=True):
            rows.append(more)
    block = box_mesh((WIDTH, WIDTH, UPPER), (3, 4, 2), origin=(0.0, 0.0, BASE + LAYER))
    n, m = lower.n_nodes, lower.n_tets
    mesh = Mesh(nodes=np.vstack([lower.nodes, block.nodes]), tets=np.vstack([lower.tets, block.tets + n]).astype(np.int32),
                tet_body=np.concatenate([body, np.full(block.n_tets, 3)]).astype(np.int32),
                tris=np.vstack([lower.tris, *inner[0], block.tris + n]).astype(np.int32),
                tri_face=np.concatenate([lower.tri_face, *inner[1], block.tri_face + 6]).astype(np.int32),
                tri_tet=np.concatenate([lower.tri_tet, *inner[2], block.tri_tet + m]).astype(np.int32),
                tri_local=np.concatenate([lower.tri_local, *inner[3], block.tri_local]).astype(np.int8))
    mesh.validate()
    return mesh


@pytest.mark.parametrize("listed", [1, 2])
def test_a_layer_that_shares_its_nodes_with_one_part_lies_between_it_and_the_next(listed):
    """A layer of 1 mm (k = 1 W/(m K)) glued on a base, and a block with its own mesh on the layer. The top of the
    base is 1 mm under the block, closer than a tenth of the 16.7 mm triangles, and it is in the list of triangles:
    but there is solid on both sides of it, so it is no surface and nothing lies against it. Only the top of the layer
    touches the block, over all 25 cm^2, whether the face between base and layer is listed once (a glued face) or
    once per side.

    When the glued face was taken for a surface, the check on the parts asked for a contact from the base to the
    block, and with it 49.88 of the 50 W passed the layer by (a rise of 13.2 K where 33.2 K is right). That contact is
    refused by name now. Named beside the true face in one contact, the inner face takes no part, which the check
    says; the temperatures are those of the true contact."""
    mesh = with_a_layer(listed)
    materials = {1: material(K_LOWER), 2: material(K_LAYER), 3: material(K_LOWER)}
    layer_top, block_bottom, block_top = face(1, Z1), face(2, Z0), face(2, Z1)
    assert sorted(set(mesh.tri_face[tc.inner_triangles(mesh)].tolist())) == [ON_THE_BASE, UNDER_THE_LAYER][:listed]
    _, pairs, _ = tc.touching_shares(mesh, tc.separate_groups(mesh)[1][mesh.tri_tet])
    assert sorted(pairs) == [(layer_top, block_bottom)] and pairs[layer_top, block_bottom] == pytest.approx(WIDTH**2, rel=ROUND_OFF, abs=0.0)
    past = between(mesh, ON_THE_BASE, block_bottom)
    assert past.area == 0.0 and past.area_a == 0.0 and past.screened == 0.0
    assert past.inner_a == pytest.approx(WIDTH**2, rel=ROUND_OFF, abs=0.0) and past.inner_b == 0.0

    true = contact(layer_top, block_bottom, conductance=CONDUCTANCE)
    rise = FLUX * (BASE / K_LOWER + LAYER / K_LAYER + 1.0 / CONDUCTANCE + UPPER / K_LOWER)  # 37.2 K
    system, T = through(mesh, [true], materials, top=block_top)
    assert T[mesh.face_nodes([block_top])] - T_FIXED == pytest.approx(rise, rel=EXACT_HEAT, abs=0.0)
    parts = tc.parts_check(mesh, system.contacts)
    assert parts.status == "pass" and parts.details["touching_without_contact"] == []
    check = tc.contact_check(system.contacts, T)
    assert check.status == "pass" and check.details["contacts"][0]["inside_a_part"] == 0.0

    by_the_layer = contact(ON_THE_BASE, block_bottom, conductance=CONDUCTANCE)
    with pytest.raises(InputError, match="but face 13 lies inside a part over all of its area") as e:
        through(mesh, [true, by_the_layer], materials, top=block_top)
    assert e.value.code == "contact_faces_covered" and "contact 1 joins face 13 and face 11" in str(e.value)
    assert e.value.hint == "contacts[1]: name the outer face of the body that lies in front instead, the one that lies against face 11"
    with pytest.raises(InputError) as other_way:
        through(mesh, [true, contact(block_bottom, ON_THE_BASE)], materials, top=block_top)
    assert other_way.value.code == "contact_faces_covered" and "but face 13 lies inside a part" in str(other_way.value)

    lumped = {**true, "faces_a": faces(layer_top, ON_THE_BASE)}
    system, T = through(mesh, [lumped], materials, top=block_top)
    assert T[mesh.face_nodes([block_top])] - T_FIXED == pytest.approx(rise, rel=EXACT_HEAT, abs=0.0)
    check = tc.contact_check(system.contacts, T)
    assert check.status == "warn" and check.details["contacts"][0]["inside_a_part"] == pytest.approx(WIDTH**2, rel=ROUND_OFF, abs=0.0)
    assert ("Area of the faces named lies inside a part, where two bodies share their nodes, and is no surface: 25 cm^2 of contacts[0]. "
            "Nothing lies against it, and it takes no part in the contact.") in check.message


def test_faces_that_are_back_to_back_do_not_touch():
    """Two sheets 1 mm thick on 25 mm triangles, one on the other. Their outer faces are 2 mm apart, 0.08 of the triangle
    size, and they look away from each other: only the two faces between the sheets touch. A contact between the outer
    faces is refused with the distance that was seen."""
    mesh = stack(WIDTH, (0.001, 0.001), [(2, 2, 1), (3, 3, 1)])
    below, inner_lower, inner_upper, above = face(1, Z0), face(1, Z1), face(2, Z0), face(2, Z1)
    share, pairs, _ = tc.touching_shares(mesh, tc.separate_groups(mesh)[1][mesh.tri_tet])
    assert list(pairs) == [(inner_lower, inner_upper)] and pairs[inner_lower, inner_upper] == pytest.approx(WIDTH**2, rel=ROUND_OFF, abs=0.0)
    assert share[np.isin(mesh.tri_face, [below, above])].max() == 0.0
    assert share[np.isin(mesh.tri_face, [inner_lower, inner_upper])] == pytest.approx(1.0, rel=ROUND_OFF, abs=0.0)
    outer = between(mesh, below, above)
    assert outer.area == 0.0 and outer.nearest_left_out == pytest.approx(0.002, rel=ROUND_OFF, abs=0.0)
    with pytest.raises(InputError, match="do not lie against each other anywhere .where one lies over the other they are at least 2 mm apart") as e:
        th.assemble_thermal(mesh, study([], [contact(below, above, conductance=CONDUCTANCE)]), MATERIALS)
    assert e.value.code == "contact_faces_apart"


def test_a_contact_between_two_faces_of_one_body_is_refused():
    """The top and the bottom of one plate 1 mm thick: heat inside a body is conducted by its elements, and a contact
    between two of its faces would be a second path. It is refused by name whatever it says, also between two faces
    that share an edge; the faces of one body are never compared, so they have no area in common."""
    plate = box_mesh((WIDTH, WIDTH, 0.001), (2, 2, 1))
    assert tc.find_interface(plate, [Z0], [Z1]).area == 0.0
    joints = [contact(Z1, Z0, conductance=CONDUCTANCE), contact(Z1, Z0), {**contact(Z1, Z0, conductance=CONDUCTANCE), "kind": "frictionless"},
              contact(Z1, X1)]
    for joint in joints:
        with pytest.raises(InputError, match="which are both faces of body 1") as e:
            th.assemble_thermal(plate, study([], [joint]), {1: material(K_LOWER)})
        assert e.value.code == "contact_same_body" and "contacts[0]" in e.value.hint
    assert tc.refusal(study([], [joints[0]])) is None  # without the mesh nothing shows it


@pytest.mark.parametrize("lift", [0.003, 0.03])
def test_a_face_named_in_a_contact_that_lies_against_nothing_is_said(lift):
    """One contact names the bottoms of two parts. One lies on the block; the other is ``lift`` above it and has a
    film of its own. Nothing crosses to that part: it stays at the 700 K of its own film (to 1.5e-14), and the check
    on the contacts names its face. 3 mm above, the block's top still sees it within reach, and the area left out is
    said as well; 30 mm above nothing was said at all, and the check passed."""
    mesh = join([box_mesh((WIDTH, WIDTH, LOWER), COARSE), box_mesh((0.02, WIDTH, 0.01), (2, 5, 1), origin=(0.0, 0.0, LOWER)),
                 box_mesh((0.02, WIDTH, 0.01), (2, 5, 1), origin=(0.03, 0.0, LOWER + lift))])
    on_the_block, above = face(2, Z0), face(3, Z0)
    conditions = [{"kind": "fixed_temperature", "faces": faces(face(1, Z0)), "temperature": T_FIXED},
                  {"kind": "heat_flux", "faces": faces(face(2, Z1), face(3, Z1)), "flux": FLUX},
                  {"kind": "convection", "faces": faces(face(3, Z1)), "coefficient": 50.0, "ambient_temperature": T_FIXED}]
    joint = {"kind": "bonded", "faces_a": faces(JOINT[0]), "faces_b": faces(on_the_block, above), "conductance": CONDUCTANCE}
    system = th.assemble_thermal(mesh, study(conditions, [joint]), {body: material(K_LOWER) for body in (1, 2, 3)})
    T = th.solve_steady(system)
    assert system.contacts[0].idle == (above,)
    assert T[nodes_of(mesh, 3)].max() == pytest.approx(T_FIXED + FLUX / 50.0, rel=ROUND_OFF, abs=0.0)  # 700 K: its own film alone
    check = tc.contact_check(system.contacts, T)
    words = f"Faces named in a contact lie against nothing of its other side, and no heat crosses them: face {above} of contacts[0]."
    assert check.status == "warn" and words in check.message
    assert ("passes no heat: 10 cm^2 of contacts[0], at least 3 mm apart" in check.message) == (lift == 0.003)
    assert tc.idle_faces(mesh, [JOINT[0]], [on_the_block, above], [system.contacts[0].interface]) == (above,)
    # the same contact without that face has nothing to warn of
    alone = th.assemble_thermal(mesh, study(conditions, [contact(JOINT[0], on_the_block, conductance=CONDUCTANCE)]),
                                {body: material(K_LOWER) for body in (1, 2, 3)})
    assert alone.contacts[0].idle == () and tc.contact_check(alone.contacts, th.solve_steady(alone)).status == "pass"
    # without its own film the part has no level, and the refusal names the contact that brings it nothing
    no_film = th.assemble_thermal(mesh, study(conditions[:2], [joint]), {body: material(K_LOWER) for body in (1, 2, 3)})
    with pytest.raises(InputError) as refused:
        th.solve_steady(no_film)
    assert refused.value.code == "unanchored_thermal" and refused.value.details == {"bodies": [3], "idle_faces": {"contacts[0]": (above,)}}
    assert (f"on bodies [3]: no fixed temperature, convection or radiation, and no heat crosses to another part (contacts[0] names "
            f"face {above} there, of which nothing lies against the other side of that contact)") in str(refused.value)
    assert refused.value.hint.endswith("or run a transient; or name in the contact the faces that lie against each other")


def test_one_contact_over_two_joints_of_a_stack_is_refused_with_the_way_out():
    """Three slabs stacked, and ONE contact for both joints: the tops of slabs 1 and 2 against the bottoms of slabs 2
    and 3. Slab 2 has a face on both sides, and the two sides of one contact must belong to different bodies. The
    refusal says that, names the two faces of slab 2 and gives the way out; it once said the faces named were 'both
    faces of body 2', which is not true of the top of slab 1 or the bottom of slab 3. With a contact for each joint the
    study runs, and all of the 50 W cross each (to 6.2e-14)."""
    mesh = stack(WIDTH, (LOWER, UPPER, 0.01), [COARSE, FINE, (2, 2, 1)])
    materials = {**MATERIALS, 3: MATERIALS[1]}
    tops, bottoms = (face(1, Z1), face(2, Z1)), (face(2, Z0), face(3, Z0))
    both_joints = {"kind": "bonded", "faces_a": faces(*tops), "faces_b": faces(*bottoms), "conductance": CONDUCTANCE}
    with pytest.raises(InputError) as e:
        th.assemble_thermal(mesh, study([], [both_joints]), materials)
    assert e.value.code == "contact_same_body"
    assert ("contact 0 joins faces 6, 12 and faces 11, 17, and body 2 has faces on both sides (face 12 on the first, face 11 on the "
            "second): the two sides of one contact must belong to different bodies") in str(e.value)
    assert "which are both faces of" not in str(e.value)
    assert e.value.hint == ("contacts[0]: give each joint a contact of its own: one contact for each pair of bodies that touch, with "
                            "faces of the one body on its first side and faces of the other on its second")
    one_each = [contact(tops[0], bottoms[0], conductance=CONDUCTANCE), contact(tops[1], bottoms[1], conductance=CONDUCTANCE)]
    system, T = through(mesh, one_each, materials, top=face(3, Z1))
    assert [c.heat(T) for c in system.contacts] == pytest.approx([-FLUX * WIDTH**2] * 2, rel=EXACT_HEAT, abs=0.0)  # measured 6.2e-14


# ------------------------------------------------------------------ curved faces and curved rims
def ring(degrees_per_element: float):
    """Two thin rings meshed apart, the inner one with three elements round the arc and the outer one with four:
    their triangles are about as long round the cylinder as along it."""
    angle = 3.0 * math.radians(degrees_per_element)
    radius = WIDTH / angle  # of the cylinder on which the two touch
    inner, outer = 0.004, 0.008  # m, the two thicknesses

    def bend(x: np.ndarray) -> np.ndarray:
        turn, r = angle * x[:, 0] / WIDTH, radius - inner + x[:, 2]
        return np.column_stack([r * np.sin(turn), x[:, 1], r * np.cos(turn)])

    return reshaped(stack(WIDTH, (inner, outer), [(3, 3, 1), (4, 4, 1)]), bend), radius, angle, (inner, outer)


#: Per case of ``ring``: the limits of the area that found a partner over the whole area of each side (relative), of the
#: conducting area against the cylinder and of the heat against a thick tube. Twice what was measured, which is:
#: 60 degrees per element 1.9e-5 and 3.1e-6, 7.7e-4, 5.4e-4; 90 degrees 1.8e-4 and 3.1e-5, 3.6e-3, 2.4e-3.
RING_LIMITS = {60.0: (4e-5, 1.6e-3, 1.1e-3), 90.0: (3.6e-4, 7.2e-3, 4.8e-3)}


@pytest.mark.parametrize("degrees", sorted(RING_LIMITS))
def test_coarse_rings_touch_over_all_of_both_faces(degrees):
    """An arc of three elements of 60 (and of 90) degrees each on the inner ring against four on the outer one, both
    begun at the same angle. Both meshes have their nodes on the cylinder and differ between the nodes by a share of the
    element size that grows with the angle of an element, so a distance measured from the flat triangles would leave
    area out here. Measured along the normal of the curved faces, all of both sides has a partner and nothing is left
    out; the distance found (0.2 and 0.8 % of the element size) is what the curved elements explain, so the check does
    not warn. What remains is how well parabolas of 60 or 90 degrees follow a circle. Rings that do not begin at the
    same angle are in ``test_coarse_rings_turned_against_each_other_touch_over_all_of_both_faces``."""
    mesh, radius, angle, (inner, outer) = ring(degrees)
    matched, area, heat = RING_LIMITS[degrees]
    face_ = between(mesh)
    assert face_.matched_a == pytest.approx(face_.area_a, rel=matched, abs=0.0) and face_.matched_b == pytest.approx(face_.area_b, rel=matched, abs=0.0)
    assert face_.left_out == 0.0 and face_.screened == 0.0 and face_.open_share == 0.0
    assert 1e-3 < face_.gap_share < 1e-2
    assert face_.area == pytest.approx(radius * angle * WIDTH, rel=area, abs=0.0)
    hot, cold = 350.0, 300.0
    spec = study([{"kind": "fixed_temperature", "faces": faces(face(1, Z0)), "temperature": hot},
                  {"kind": "fixed_temperature", "faces": faces(face(2, Z1)), "temperature": cold}], [contact(*JOINT, conductance=CONDUCTANCE)])
    system = th.assemble_thermal(mesh, spec, MATERIALS)
    T = th.solve_steady(system)
    span = angle * WIDTH
    resistance = (math.log(radius / (radius - inner)) / (K_LOWER * span) + 1.0 / (CONDUCTANCE * radius * span)
                  + math.log((radius + outer) / radius) / (K_UPPER * span))
    assert system.contacts[0].heat(T) == pytest.approx((hot - cold) / resistance, rel=heat, abs=0.0)
    assert tc.contact_check(system.contacts, T).status == "pass"


RING_RADIUS = 4.0 * (WIDTH / 3.0) / (2.0 * math.pi)  # m: four elements of 16.7 mm round the circle on which the rings touch
RING_INNER, RING_OUTER = 0.004, 0.008  # m, the two thicknesses


def whole_rings(n_inner: int, n_outer: int, turned: float, clearance: float = 0.0, radius: float = RING_RADIUS):
    """Two rings round a whole circle, meshed apart, with ``n_inner`` and ``n_outer`` elements round and three and four
    along the axis. The outer one is turned by ``turned`` degrees against the inner one, as two meshers leave them, and
    its bore is ``clearance`` wider than the inner ring. All nodes lie on their cylinders, which touch at ``radius``."""
    flat = stack(WIDTH, (RING_INNER, RING_OUTER), [(n_inner, 3, 1), (n_outer, 4, 1)])
    outer = np.isin(np.arange(flat.n_nodes), nodes_of(flat, 2))

    def bend(x: np.ndarray) -> np.ndarray:
        turn = 2.0 * math.pi * x[:, 0] / WIDTH + np.where(outer, math.radians(turned), 0.0)
        r = radius - RING_INNER + x[:, 2] + np.where(outer, clearance, 0.0)
        return np.column_stack([r * np.sin(turn), x[:, 1], r * np.cos(turn)])

    return reshaped(flat, bend)


#: Elements round the inner and the outer ring and the angle between the two meshes, with the limits of the area that
#: found a partner over the whole area of each side, of the conducting area against the cylinder and of the heat
#: against a thick tube: twice what was measured (given beside each). With the 60 degrees judged on the flat
#: triangles, before the cut, the first case lost 22 % of its area and 11 % of its heat, with no warning.
TURNED_RINGS = {
    (4, 4, 20.0): (3.5e-4, 1.1e-2, 9.5e-3),  # measured 1.7e-4, 5.4e-3, 4.7e-3
    (4, 4, 29.0): (3.7e-4, 1.1e-2, 9.1e-3),  # 1.8e-4, 5.3e-3, 4.5e-3
    (4, 5, 0.0): (3.6e-4, 7.7e-3, 5.5e-3),  # 1.8e-4, 3.8e-3, 2.8e-3
    (5, 5, 10.0): (1.0e-4, 4.7e-3, 5.0e-3),  # 5.0e-5, 2.3e-3, 2.5e-3
    (6, 4, 10.0): (3.6e-4, 6.5e-3, 8.5e-3),  # 1.8e-4, 3.3e-3, 4.2e-3
}


@pytest.mark.parametrize("rings", sorted(TURNED_RINGS))
def test_coarse_rings_turned_against_each_other_touch_over_all_of_both_faces(rings):
    """Four to six elements round a whole circle, the outer ring turned against the inner one. Two triangles that lie
    on each other then have flat normals up to 90 degrees from opposed, and the normals of their curved surfaces at the
    points that are paired differ by a few degrees. The 60 degree rule is judged there, so all of both faces has a
    partner, nothing is left out, a cooling study finds both faces covered, and the heat is that of a thick tube to what
    four to six parabolas round a circle allow."""
    mesh = whole_rings(*rings)
    matched, area, heat = TURNED_RINGS[rings]
    face_ = between(mesh)
    assert abs(face_.matched_a / face_.area_a - 1.0) < matched and abs(face_.matched_b / face_.area_b - 1.0) < matched
    assert face_.left_out == 0.0 and face_.screened == 0.0 and face_.open_share == 0.0
    whole = 2.0 * math.pi * RING_RADIUS * WIDTH
    assert abs(face_.area / whole - 1.0) < area
    hot, cold = 350.0, 300.0
    spec = study([{"kind": "fixed_temperature", "faces": faces(face(1, Z0)), "temperature": hot},
                  {"kind": "fixed_temperature", "faces": faces(face(2, Z1)), "temperature": cold}], [contact(*JOINT, conductance=CONDUCTANCE)])
    system = th.assemble_thermal(mesh, spec, MATERIALS)
    T = th.solve_steady(system)
    span = 2.0 * math.pi * WIDTH
    resistance = (math.log(RING_RADIUS / (RING_RADIUS - RING_INNER)) / (K_LOWER * span) + 1.0 / (CONDUCTANCE * whole)
                  + math.log((RING_RADIUS + RING_OUTER) / RING_RADIUS) / (K_UPPER * span))
    assert abs(system.contacts[0].heat(T) * resistance / (hot - cold) - 1.0) < heat
    assert tc.contact_check(system.contacts, T).status == "pass"
    covered, pairs, _ = tc.touching_shares(mesh, tc.separate_groups(mesh)[1][mesh.tri_tet])
    assert sorted(pairs) == [JOINT] and covered[np.isin(mesh.tri_face, JOINT)].min() > 1.0 - matched  # measured 1 to 1e-6


def test_a_clearance_between_round_faces_is_told_from_what_two_meshes_differ_by():
    """Two meshes of one cylinder do not lie on each other between their nodes: a parabola through three points of an
    arc stays inside it. That much distance is no gap (``_off_the_arc``): rings of 15 degrees per element that fit
    are 3.5e-5 of the element size apart at most, and the check passes. With a bore 0.5 mm wider the faces still
    count as touching, at 3 % of the element size, and the check warns, as it does on flat faces. With 90 degrees per
    element the two meshes differ by 0.9 % of the element size, which passes, and a clearance of 1 mm is warned of.
    Before, the whole rise of the mid-side nodes over their chords was taken off, and neither clearance was seen."""
    cases = ((24, 0.5e-3, 3.51e-5, 0.0303, 0.0302), (4, 1.0e-3, 8.57e-3, 0.0890, 0.0639))  # the last three were measured
    for elements, clearance, fitting, apart, unexplained in cases:
        radius = elements / 4.0 * RING_RADIUS  # the triangles stay 16.7 mm round and along
        fits = between(whole_rings(elements, elements + 1, 2.0, radius=radius))
        assert fits.open_share == 0.0 and fits.left_out == 0.0 and abs(fits.gap_share / fitting - 1.0) < 0.01
        system, T = through(whole_rings(elements, elements + 1, 2.0, clearance, radius), [contact(*JOINT, conductance=CONDUCTANCE)])
        loose = system.contacts[0].interface
        assert abs(loose.gap_share / apart - 1.0) < 0.01 and abs(loose.open_share / unexplained - 1.0) < 0.01
        check = tc.contact_check(system.contacts, T)
        assert check.status == "warn" and "The faces are apart where they count as touching: contacts[0]" in check.message


#: The six nodes (m) of a curved triangle on the bore of a tube of 8 mm radius, as gmsh meshed it at 2 mm. The tube
#: that fits in the bore was meshed apart and got the same triangle on its own nodes: 639 of the 644 triangles of the
#: two faces were such twins.
TWIN = np.array([[0.0037177853763501693, -0.007083648205225669, 0.018766160534719648],
                 [0.0053049812659263776, -0.005988085985368794, 0.01833081359518589],
                 [0.004544517973849262, -0.0065838709271492405, 0.02],
                 [0.004544517973849262, -0.0065838709271492405, 0.018548487064952768],
                 [0.004933750981028358, -0.006297467844872391, 0.019165406797592942],
                 [0.004138702513421272, -0.006846250178411569, 0.019383080267359822]])
TWIN_DEPTH = 0.0015  # m, the height of the two tetrahedra on the triangle


def twins(moved: float = 0.0, seed: int = 0) -> Mesh:
    """Two tetrahedra with straight sides but for one face each: the curved triangle ``TWIN``, which is face 1 of
    body 1 and, on nodes of its own, face 2 of body 2 on the other side of it. ``moved``: the six nodes of the second
    are moved by up to that share of the triangle's size, each its own way, as a file with few digits leaves them."""
    normal = np.cross(TWIN[1] - TWIN[0], TWIN[2] - TWIN[0])
    size = math.sqrt(np.linalg.norm(normal))
    normal /= np.linalg.norm(normal)
    nodes = np.zeros((2, 10, 3))
    for body, side in enumerate((-1.0, 1.0)):
        # the triangle is the first face of its tetrahedron, seen from outside: the second body sees it turned over
        nodes[body, TET_FACES[0]] = TWIN if body == 0 else TWIN[[0, 2, 1, 5, 4, 3]]
        nodes[body, 3] = TWIN[:3].mean(axis=0) + side * TWIN_DEPTH * normal
        for edge in (3, 4, 5):
            nodes[body, 4 + edge] = nodes[body, TET_EDGES[edge]].mean(axis=0)
    nodes[1, TET_FACES[0]] += moved * size * np.random.default_rng(seed).uniform(-1.0, 1.0, (6, 3))
    tets = np.arange(20, dtype=np.int32).reshape(2, 10)
    mesh = Mesh(nodes=nodes.reshape(20, 3), tets=tets, tet_body=np.array([1, 2], dtype=np.int32), tris=tets[:, TET_FACES[0]],
                tri_face=np.array([1, 2], dtype=np.int32), tri_tet=np.array([0, 1], dtype=np.int32), tri_local=np.zeros(2, dtype=np.int8))
    mesh.validate()
    return mesh


def test_two_curved_triangles_on_the_same_six_points_touch_over_all_their_area():
    """Coincident round faces of two parts that are meshed apart can get the same triangles. The outline of the one
    then lies on the sides of the other to round-off (4.4e-16 of a reference coordinate, on either side), and cutting
    it there by the sign alone made a corner at every change of sign: 31 corners where there was room for 30, and the
    pair was refused as folded, with it every study on that mesh. A corner that near a side now lies on it, and the
    room for corners is counted. The two triangles touch over all their area (to 1.3e-10: two rules for one area),
    named in either order, and the search for parts that touch finds them."""
    mesh = twins()
    for a, b in ((1, 2), (2, 1)):
        found = between(mesh, a, b)
        assert found.left_out == 0.0 and found.largest_gap < 3e-17  # m; measured 2.6e-18
        assert abs(found.matched_a / found.area_a - 1.0) < 1.3e-9 and abs(found.matched_b / found.area_b - 1.0) < 1.3e-9
    covered, pairs, _ = tc.touching_shares(mesh, tc.separate_groups(mesh)[1][mesh.tri_tet])
    assert sorted(pairs) == [(1, 2)] and np.abs(covered - 1.0).max() < 1.3e-9


@pytest.mark.parametrize(("moved", "limit"), [(1e-13, 1.3e-9), (1e-10, 1.0e-8), (1e-7, 3.5e-6)])  # measured 1.3e-10, 1.0e-9, 3.5e-7
def test_twin_triangles_whose_nodes_differ_a_little_are_cut_and_not_refused(moved, limit):
    """The nodes of the second triangle moved by a share of its size, forty ways: below what counts as on a side,
    above it, and far above it. The outline then crosses the sides of the other triangle here and there (up to 26
    corners where 24 were handed in); none is refused, and the area that touches is the area of each triangle to
    about the share by which the nodes were moved."""
    for seed in range(40):
        found = between(twins(moved, seed), 1, 2)
        assert abs(found.matched_a / found.area_a - 1.0) < limit and abs(found.matched_b / found.area_b - 1.0) < limit
        assert found.left_out < limit * found.area_a


WASHER_INNER, WASHER_OUTER = 0.02, 0.04  # m


def quarter_washer(lower, upper):
    """The two blocks as a quarter of a flat washer, as a mesher makes one: x becomes the radius and y the angle for
    the corner nodes, and a mid-side node lies at the middle of its two corners, so every edge is straight, except
    on the two round rims, where it lies on the circle. The interface stays flat; only its rims are curved."""
    flat = stack(WIDTH, (LOWER, UPPER), [lower, upper])
    x = flat.nodes
    radius = WASHER_INNER + (WASHER_OUTER - WASHER_INNER) * x[:, 0] / WIDTH
    turn = 0.5 * math.pi * x[:, 1] / WIDTH
    nodes = np.column_stack([radius * np.cos(turn), radius * np.sin(turn), x[:, 2]])
    on_rim = (np.abs(x[:, 0]) < 1e-12) | (np.abs(x[:, 0] - WIDTH) < 1e-12)
    for k, (i, j) in enumerate(TET_EDGES):
        middle, a, b = flat.tets[:, 4 + k], flat.tets[:, i], flat.tets[:, j]
        straight = 0.5 * (nodes[a] + nodes[b])
        along_rim = on_rim[a] & on_rim[b] & (np.abs(x[a, 0] - x[b, 0]) < 1e-12)
        at = np.arctan2(straight[:, 1], straight[:, 0])
        on_circle = np.column_stack([radius[a] * np.cos(at), radius[a] * np.sin(at), straight[:, 2]])
        nodes[middle] = np.where(along_rim[:, None], on_circle, straight)
    by_node = nodes
    return reshaped(flat, lambda _: by_node)


def washer_error(lower, upper) -> tuple[float, float, float]:
    """The patch test on the washer: the largest error at a node (K) of two slabs in series with a contact conductance
    under a uniform flux, and the shares of the two sides that found a partner."""
    mesh = quarter_washer(lower, upper)
    system, T = through(mesh, [contact(*JOINT, conductance=CONDUCTANCE)])
    z = mesh.nodes[:, 2]
    exact = T_FIXED + FLUX * z / K_LOWER
    above = nodes_of(mesh, 2)
    exact[above] = T_FIXED + FLUX * LOWER / K_LOWER + FLUX / CONDUCTANCE + FLUX * (z[above] - LOWER) / K_UPPER
    interface = system.contacts[0].interface
    assert tc.contact_check(system.contacts, T).status == "pass" and interface.left_out == 0.0
    return float(np.abs(T - exact).max()), interface.share_a, interface.share_b


def test_a_flat_interface_with_a_round_rim_passes_a_uniform_flux():
    """A flat interface whose rims are arcs: the triangles at a rim have one curved side. The two meshes round the
    same arc with different parabolas, so slivers at the rim have no partner and the patch test is no longer exact;
    with the cut made along the curved sides the rest is small and falls fast with the mesh.

    Elements round the full circle, lower against upper: 12 against 20 leaves 5.7e-3 K at the worst node (of a 4 K jump
    and a 42 K rise) with 99.995 % and 99.98 % of the two sides matched; 24 against 40 leaves 4.3e-4 K (order 3.7). With
    the same 20 elements round on both sides the two parabolas are the same and 1.0e-6 K is left. Cut along the chords
    of the rim instead, the first case was 1.2 K off, with 98.8 % and 95.2 % matched."""
    coarse, share_a, share_b = washer_error((3, 3, 2), (4, 5, 3))
    fine, _, _ = washer_error((6, 6, 4), (8, 10, 6))
    assert coarse < 9e-3 and fine < 7e-4 and math.log2(coarse / fine) > 3.0  # K: measured 5.7e-3 and 4.3e-4, order 3.7
    assert share_a > 0.9999 and share_b > 0.9997  # measured 0.99995 and 0.99983
    same, share_a, share_b = washer_error((3, 5, 2), (4, 5, 3))
    assert same < 1e-5 and share_a > 1.0 - 1e-6 and share_b > 1.0 - 1e-6  # K: measured 1.0e-6; shares 1 to 1e-8


# ------------------------------------------------------------------ the search
def test_one_large_triangle_far_away_does_not_widen_the_search():
    """Two thin plates on fine triangles, and one coarse block a metre away. The triangles are looked up in classes of
    size, each with its own reach, so the block adds only the pairs among its own twelve triangles: 70 436 candidate
    pairs without it and 70 580 with it. With one reach for all, set by the largest triangle, they were 1 185 460."""
    lower = box_mesh((WIDTH, WIDTH, 0.002), (12, 12, 1))
    upper = box_mesh((WIDTH, WIDTH, 0.002), (10, 10, 1), origin=(0.0, 0.0, 0.002))
    block = box_mesh((WIDTH, WIDTH, WIDTH), (1, 1, 1), origin=(1.0, 0.0, 0.0))

    def candidates(mesh) -> int:
        triangles = tc._Triangles.of(mesh, np.arange(mesh.n_tris), tc.solid_labels(mesh))
        return sum(len(i) for i, _ in tc._candidates(triangles, triangles))

    alone, with_block = candidates(join([lower, upper])), candidates(join([lower, upper, block]))
    assert with_block - alone == block.n_tris**2 == 144
    assert alone < 70 * (lower.n_tris + upper.n_tris)  # measured 61 for each triangle: its neighbours on four thin faces
    mesh = join([lower, upper, block])
    _, pairs, _ = tc.touching_shares(mesh, tc.separate_groups(mesh)[1][mesh.tri_tet])
    assert list(pairs) == [(face(1, Z1), face(2, Z0))] and pairs[face(1, Z1), face(2, Z0)] == pytest.approx(WIDTH**2, rel=ROUND_OFF, abs=0.0)


def test_a_coarse_part_under_two_fine_ones_costs_what_its_pieces_overlap(monkeypatch):
    """Two thin plates on fine triangles, the one on the other, and both on one coarse block. The two triangles on top
    of the block see the bottom of the lower plate at no distance and that of the upper plate 5 mm further, both
    within a tenth of their 0.1 m legs, so for every point the nearer one has to be sorted out. A point is compared
    with the pieces that lie near it: 18 627 comparisons with 12 and 13 cells across the plates and 72 800 with 24 and
    25, 3.9 times as many for four times the triangles. With every piece of a triangle against every other they were
    300 528 and 4 354 272, 14.5 times as many (and 408 MiB at the peak where 76 MiB are needed now)."""
    compared = []
    inside = tc._inside

    def counted(points, polygon, count):
        compared.append(points.shape[0] * points.shape[1])
        return inside(points, polygon, count)

    monkeypatch.setattr(tc, "_inside", counted)
    side, thickness = 0.1, 0.005  # m

    def comparisons(cells: int) -> int:
        mesh = join([box_mesh((side, side, thickness), (cells, cells, 1)),
                     box_mesh((side, side, thickness), (cells + 1, cells + 1, 1), origin=(0.0, 0.0, thickness)),
                     box_mesh((side, side, side), (1, 1, 1), origin=(0.0, 0.0, -side))])
        compared.clear()
        _, pairs, _ = tc.touching_shares(mesh, tc.separate_groups(mesh)[1][mesh.tri_tet])
        assert sorted(pairs) == [(face(1, Z0), face(3, Z1)), (face(1, Z1), face(2, Z0))]  # the block does not touch the upper plate
        assert list(pairs.values()) == pytest.approx([side**2, side**2], rel=ROUND_OFF, abs=0.0)
        return sum(compared)

    few, many = comparisons(12), comparisons(24)
    assert few < 20_000 and many < 80_000  # measured 18 627 and 72 800
    assert many < 4.5 * few  # measured 3.91: as the number of triangles, not as its square
