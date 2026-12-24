"""A sharp inside corner where the outer faces of two joined bodies meet is a singularity like one inside a single body.

The mesh lists the side that two bodies with shared nodes have in common once. With it, the edge where their outer faces
meet belongs to three triangles, and the search for sharp edges, which looks at edges of two triangles, did not see it:
a block on a plate was told to refine its mesh at a corner where no mesh gives a converged stress.
"""

import numpy as np
import pytest

from fea.core.geometry import BodiesById, FacesById
from fea.core.materials import get_material
from fea.core.mesh import TET_FACES, Mesh, boundary_tris
from fea.core.study import Fixed, ForceLoad, MaterialAssignment, StudySpec
from fea.core.testing import box_mesh
from fea.fem import error
from fea.results import singular
from fea.studies.run import run_study

S = 0.01  # m: the plate is 4 x 2 x 1 of these, the block 2 x 2 x 1 and stands in the middle of the plate
PLATE_TOP, BLOCK_SIDES, BLOCK_TOP, PLATE_BOTTOM = 6, (8, 9), 10, 5
STEEL, ALUMINIUM = get_material("steel"), get_material("aluminum_6061_t6")


def block_on_plate(n: int = 2, *, bodies: int = 2) -> Mesh:
    """A block on a plate with shared nodes: as two bodies with their common side listed once, or as one body."""
    box = box_mesh((4 * S, 2 * S, 2 * S), (4 * n, 2 * n, 2 * n))
    centre = box.nodes[box.tets[:, :4]].mean(axis=1)
    keep = ~((centre[:, 2] > S) & ((centre[:, 0] < S) | (centre[:, 0] > 3 * S)))
    used = np.unique(box.tets[keep])
    index = np.full(box.n_nodes, -1)
    index[used] = np.arange(len(used))
    tets, nodes = index[box.tets[keep]], box.nodes[used]
    low = nodes[tets[:, :4]].mean(axis=1)[:, 2] < S
    body = np.where(low, 1, 2).astype(np.int32) if bodies == 2 else np.ones(len(tets), dtype=np.int32)
    tris, tri_tet, tri_local = boundary_tris(tets)
    c = nodes[tris[:, :3]].mean(axis=1)
    face, under, everywhere = np.zeros(len(tris), dtype=np.int32), c[:, 2] < S, np.ones(len(tris), dtype=bool)
    for axis, value, tag, where in ((0, 0.0, 1, under), (0, 4 * S, 2, under), (1, 0.0, 3, under), (1, 2 * S, 4, under),
                                    (2, 0.0, PLATE_BOTTOM, under), (2, S, PLATE_TOP, everywhere), (0, S, 8, ~under), (0, 3 * S, 9, ~under),
                                    (2, 2 * S, BLOCK_TOP, ~under), (1, 0.0, 11, ~under), (1, 2 * S, 12, ~under)):
        face[np.isclose(c[:, axis], value) & where & (face == 0)] = tag
    assert (face > 0).all()
    if bodies == 2:  # the side the two bodies share, once, under the plate's top face
        plate = np.flatnonzero(low)
        x = nodes[tets[plate][:, TET_FACES[:, :3]]]
        shared = np.isclose(x[..., 2], S).all(axis=2) & (x[..., 0].mean(axis=2) > S) & (x[..., 0].mean(axis=2) < 3 * S)
        t, f = np.nonzero(shared)
        tris, face = np.vstack([tris, tets[plate[t][:, None], TET_FACES[f]]]), np.r_[face, np.full(len(t), PLATE_TOP)]
        tri_tet, tri_local = np.r_[tri_tet, plate[t]], np.r_[tri_local, f]
    mesh = Mesh(nodes=nodes, tets=tets, tet_body=body, tris=tris, tri_face=face.astype(np.int32), tri_tet=tri_tet, tri_local=tri_local)
    mesh.validate()
    return mesh


def on_the_corner(mesh: Mesh, nodes: np.ndarray) -> bool:
    x = mesh.nodes[nodes]
    return bool(len(nodes)) and bool((np.isclose(x[:, 2], S) & (np.isclose(x[:, 0], S) | np.isclose(x[:, 0], 3 * S))).all())


def test_the_side_two_bodies_share_is_not_part_of_the_outside():
    joined, single = block_on_plate(), block_on_plate(bodies=1)
    outer = error.outer_triangles(joined)
    assert outer[:single.n_tris].all() and not outer[single.n_tris:].any() and joined.n_tris > single.n_tris
    assert error.outer_triangles(single).all()


@pytest.mark.parametrize("n", [2, 3])
def test_the_corner_between_two_bodies_is_found_like_the_one_inside_one_body(n):
    joined, single = block_on_plate(n), block_on_plate(n, bodies=1)
    found, same = singular.singular_edges(joined), singular.singular_edges(single)
    assert len(found.nodes) == len(same.nodes) > 0 and set(found.code.tolist()) == {singular.REENTRANT_EDGE}
    assert np.array_equal(np.unique(found.nodes), np.unique(same.nodes)) and on_the_corner(joined, np.unique(found.nodes))
    assert {tuple(sorted(pair)) for pair in found.faces.tolist()} == {(PLATE_TOP, side) for side in BLOCK_SIDES}
    edges = singular.boundary_edges(joined)  # its triangles are rows of Mesh.tris, also behind the shared side
    assert error.outer_triangles(joined)[edges.tri_a].all() and error.outer_triangles(joined)[edges.tri_b].all()
    sharp, inside = error.reentrant_edge_nodes(joined), error.reentrant_edge_nodes(single)
    assert np.array_equal(sharp, inside) and on_the_corner(joined, sharp)


def study(*materials) -> StudySpec:
    return StudySpec(name="block on a plate", type="static",
                     materials=[MaterialAssignment(bodies=BodiesById(ids=[i]), material=m) for i, m in enumerate(materials, start=1)],
                     supports=[Fixed(faces=FacesById(ids=[PLATE_BOTTOM]))],
                     loads=[ForceLoad(faces=FacesById(ids=[BLOCK_TOP]), vector=(1000.0, 0.0, -10000.0))])


def peak_check(mesh: Mesh, *materials):
    card = run_study(mesh, study(*materials), dict(enumerate(materials, start=1)), backend="inhouse").confidence
    return card, next(c for c in card.checks if c.name == "stress_peak")


def test_the_card_says_the_same_at_the_corner_of_two_bodies_as_inside_one():
    """Steel on steel is the same problem as one steel body: the peak, its place and every word about it agree."""
    card, two = peak_check(block_on_plate(3), STEEL, STEEL)
    _, one = peak_check(block_on_plate(3, bodies=1), STEEL)
    assert two.message == one.message and two.status == one.status == "fail"
    assert "sits on a suspected singularity (sharp re-entrant edge between faces 6 and" in two.message
    assert "Read the stress a short distance away, or add a fillet." in two.message and "Refine the mesh" not in two.message
    assert card.error_band["stress"] is None and "suspected singularity" in card.error_band_method["stress"]


def test_an_aluminium_block_on_a_steel_plate_gets_no_stress_band_at_the_corner():
    for n in (2, 3):  # the peak grows with the mesh: 39 MPa, then 45 MPa
        card, peak = peak_check(block_on_plate(n), STEEL, ALUMINIUM)
        assert "sharp re-entrant edge between faces 6 and" in peak.message and "keeps rising as the mesh is refined" in peak.message
        assert peak.details["singular_kind"] == "geometry" and card.error_band["stress"] is None
