"""How many elements the confidence card counts through the thinnest wall, on meshes with a known number of layers."""

import dataclasses

import numpy as np
import pytest

from fea.core.geometry import BodiesById, FacesById
from fea.core.mesh import Mesh, boundary_tris
from fea.core.study import Fixed, ForceLoad, MaterialAssignment, ModalOptions, StudySpec
from fea.core.testing import box_mesh
from fea.studies.evidence import thickness_evidence, wall_layers
from fea.studies.gates import DEFAULTS, MeshQualitySummary, mesh_gates


def of_cells(xs, ys, zs, keep) -> Mesh:
    """A solid on these grid lines (m), of the cells whose centres ``keep`` picks; face 1 is all of its surface."""
    lines = [np.asarray(a, dtype=float) for a in (xs, ys, zs)]
    counts = tuple(len(a) - 1 for a in lines)
    base = box_mesh(tuple(map(float, counts)), counts)
    nodes = np.column_stack([np.interp(base.nodes[:, i], np.arange(len(a)), a) for i, a in enumerate(lines)])
    kept = base.tets[keep(nodes[base.tets[:, :4]].mean(axis=1))]
    used = np.unique(kept)
    remap = np.full(base.n_nodes, -1)
    remap[used] = np.arange(len(used))
    tets = remap[kept]
    tris, tri_tet, tri_local = boundary_tris(tets)
    mesh = Mesh(nodes=nodes[used], tets=tets, tet_body=np.ones(len(tets), dtype=np.int32), tris=tris,
                tri_face=np.ones(len(tris), dtype=np.int32), tri_tet=tri_tet, tri_local=tri_local)
    mesh.validate()
    return mesh


def layers(mesh: Mesh):
    found = thickness_evidence(mesh, device="numpy")
    assert found.available, found.reason
    return found


@pytest.mark.parametrize("n", [1, 2, 3])
def test_a_plate_has_as_many_elements_through_it_as_it_has_layers(n):
    found = layers(box_mesh((0.1, 0.1, 0.01), (8, 8, n)))
    assert found.elements_through == n and found.thickness == pytest.approx(0.01, rel=1e-6)


def dented_plate() -> Mesh:
    """An 8 mm plate, three elements thick, with a square hole and one node of the hole's rim pushed 3 mm in and 2 mm down.

    The facets at that node lean into the hole, so a ray along their normal leaves the part through the wall of the hole
    half a millimetre away: the same as the tilted facet at the hole of the bracket.
    """
    lines = np.linspace(0.0, 0.08, 17)
    mesh = of_cells(lines, lines, np.linspace(0.0, 0.008, 4), lambda c: (np.abs(c[:, :2] - 0.04) > 0.01).any(axis=1))
    nodes = mesh.nodes.copy()
    rim = int(np.argmin(np.linalg.norm(nodes - (0.03, 0.04, 0.008), axis=1)))
    nodes[rim] += (0.003, 0.0, -0.002)
    ends = {(0, 1): 4, (1, 2): 5, (0, 2): 6, (0, 3): 7, (1, 3): 8, (2, 3): 9}
    for (a, b), mid in ends.items():  # straight edges stay straight
        nodes[mesh.tets[:, mid]] = 0.5 * (nodes[mesh.tets[:, a]] + nodes[mesh.tets[:, b]])
    out = dataclasses.replace(mesh, nodes=nodes)
    out.validate()
    return out


def test_one_tilted_facet_at_the_rim_of_a_hole_is_not_a_thin_wall():
    from fea.mesh.thickness import thickness_map

    mesh = dented_plate()
    ray = thickness_map(mesh.nodes, mesh.tris[:, :3], device="numpy").triangle_thickness
    assert np.nanmin(ray) < 0.001  # single rays do see a thin place: the card used to report 0.5 elements through 0.5 mm
    found = layers(mesh)
    assert found.elements_through == 3 and found.thickness == pytest.approx(0.008, rel=1e-6)


BLOCK = np.r_[np.linspace(0.0, 0.049, 6), np.linspace(0.05, 0.1, 6)]  # the gap from 49 to 50 mm is the rib
ACROSS = np.linspace(0.0, 0.1, 21)
UP = np.r_[np.linspace(0.0, 0.02, 5), 0.0225, 0.025]


def ribbed(c):
    """A block 100 x 100 x 20 mm with a rib 1 mm thick, 10 mm long and 5 mm tall on it: 0.4 percent of the surface."""
    return (c[:, 2] < 0.02) | ((c[:, 0] > 0.049) & (c[:, 0] < 0.05) & (np.abs(c[:, 1] - 0.05) < 0.005))


@pytest.mark.parametrize(("xs", "n"), [(BLOCK, 1), (np.sort(np.r_[BLOCK, 0.0495]), 2)])
def test_a_thin_rib_on_a_thick_part_is_found(xs, n):
    found = layers(of_cells(xs, ACROSS, UP, ribbed))
    assert found.elements_through == n and found.thickness == pytest.approx(0.001, rel=1e-6)
    if n == 1:  # far below the least share of the surface: found because it is thin from both sides
        assert found.area_share < DEFAULTS.thin_area_fraction


def test_a_thin_layer_between_two_bodies_is_found():
    """A 1 mm layer bonded to a 20 mm block: the boundary of the whole part shows 21 mm there, the body shows 1 mm."""
    mesh = of_cells(np.linspace(0, 0.06, 7), np.linspace(0, 0.06, 7), np.r_[np.linspace(0, 0.02, 5), 0.021], lambda c: c[:, 2] > 0)
    body = np.where(mesh.nodes[mesh.tets[:, :4]].mean(axis=1)[:, 2] > 0.02, 2, 1).astype(np.int32)
    found = layers(dataclasses.replace(mesh, tet_body=body))
    assert (found.elements_through, found.body) == (1, 2) and found.thickness == pytest.approx(0.001, rel=1e-6)


def test_the_count_can_be_called_with_plain_arrays():
    """The check before a run can use the same function: nodes, corner triangles and the volume behind each triangle."""
    mesh = box_mesh((0.1, 0.1, 0.01), (8, 8, 2))
    found = wall_layers(mesh.nodes, mesh.tris[:, :3], np.abs(mesh.corner_volumes()[mesh.tri_tet]), device="numpy")
    assert found.layers == 2 and found.thickness == pytest.approx(0.01, rel=1e-6)


def through(kind: str, n: float, **size):
    checks = mesh_gates(MeshQualitySummary(min_elements_through_thickness=n, **size), study_type=kind)
    return next(c for c in checks if c.name == "mesh_through_thickness")


def test_the_message_names_the_wall_and_speaks_of_what_the_study_works_out():
    said = {kind: through(kind, 1, wall_thickness=0.008, wall_face=7) for kind in ("static", "modal", "buckling", "thermal", "electronics_cooling")}
    assert all(c.status == "warn" and "Only 1 element through a wall 8 mm thick at face 7" in c.message for c in said.values())
    assert "bending stress" in said["static"].message
    assert "frequencies too high" in said["modal"].message and "buckling factors too high" in said["buckling"].message
    for kind in ("thermal", "electronics_cooling"):
        assert "stress" not in said[kind].message and "bend" not in said[kind].message and "temperature" in said[kind].message


def test_a_thin_mesh_reaches_the_card_of_a_run():
    from fea.core.materials import get_material
    from fea.studies.run import run_study

    mesh = box_mesh((0.1, 0.02, 0.004), (10, 2, 1))
    study = StudySpec(name="strip", type="modal", materials=[MaterialAssignment(bodies=BodiesById(ids=[1]), material="steel")], supports=[Fixed(faces=FacesById(ids=[1]))],
                      modal=ModalOptions(n_modes=1))
    card = run_study(mesh, study, {1: get_material("steel")}, backend="inhouse").confidence
    check = next(c for c in card.checks if c.name == "mesh_through_thickness")
    assert check.status == "warn" and "4 mm" in check.message and "frequencies too high" in check.message
    static = StudySpec(name="strip", type="static", materials=study.materials, supports=study.supports,
                       loads=[ForceLoad(faces=FacesById(ids=[2]), vector=(0.0, 0.0, -1.0))])
    card = run_study(mesh, static, {1: get_material("steel")}, backend="inhouse").confidence
    assert "bending stress" in next(c for c in card.checks if c.name == "mesh_through_thickness").message
