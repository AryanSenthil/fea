"""Mesh to VTK conversion: counts, volumes, areas, curved faces, edges, selections."""

import numpy as np
import pytest

from fea.core.errors import InputError, MeshError
from fea.core.mesh import VTK_QUADRATIC_TETRA, Mesh
from fea.core.testing import BOX_FACES, box_mesh
from fea.viz import grid

pv = pytest.importorskip("pyvista")

SIZE = (2.0, 1.0, 0.5)


@pytest.fixture(scope="module")
def box():
    return box_mesh(SIZE, (4, 3, 2))


def quarter_tube(r_in: float, r_out: float, length: float, n=(2, 4, 3)) -> Mesh:
    """A quarter of a thick tube made by mapping box_mesh nodes (r, theta, z) to (x, y, z), mid-edge nodes included."""
    m = box_mesh((r_out - r_in, np.pi / 2, length), n, origin=(r_in, 0.0, 0.0))
    r, th, z = m.nodes.T
    mesh = Mesh(nodes=np.column_stack([r * np.cos(th), r * np.sin(th), z]), tets=m.tets, tet_body=m.tet_body,
                tris=m.tris, tri_face=m.tri_face, tri_tet=m.tri_tet, tri_local=m.tri_local)
    mesh.validate()
    return mesh


def test_to_grid_counts_types_and_volumes(box):
    g = grid.to_grid(box, node_fields={"T": box.nodes[:, 0].astype(np.float32), "u": box.nodes},
                     cell_fields={"s": np.ones((box.n_tets, 4, 6))})
    assert g.n_points == box.n_nodes and g.n_cells == box.n_tets
    assert set(np.unique(g.celltypes)) == {VTK_QUADRATIC_TETRA}
    vol = g.compute_cell_sizes(length=False, area=False)["Volume"]
    assert vol.min() > 0.0
    assert vol.sum() == pytest.approx(np.prod(SIZE), rel=1e-12)
    np.testing.assert_array_equal(g.cell_data["body_id"], box.tet_body)
    assert g.point_data["u"].shape == (box.n_nodes, 3)
    assert g.point_data["T"].dtype == np.float32
    assert g.cell_data["s"].shape == (box.n_tets, 24)
    np.testing.assert_array_equal(np.asarray(g.points), box.nodes)


def test_to_grid_rejects_wrong_field_length(box):
    with pytest.raises(InputError):
        grid.to_grid(box, node_fields={"bad": np.zeros(box.n_nodes - 1)})
    with pytest.raises(InputError):
        grid.to_grid(box, cell_fields={"bad": np.zeros(box.n_tets + 1)})


def test_surface_area_matches_boundary_and_faces(box):
    s = grid.surface(box)
    lx, ly, lz = SIZE
    assert s.area == pytest.approx(2 * (lx * ly + ly * lz + lz * lx), rel=1e-12)
    flat_area, _ = box.tri_areas_normals()
    assert s.area == pytest.approx(flat_area.sum(), rel=1e-12)
    assert s.n_cells == 4 * box.n_tris
    face_area = {1: ly * lz, 2: ly * lz, 3: lx * lz, 4: lx * lz, 5: lx * ly, 6: lx * ly}
    cell_area = s.compute_cell_sizes(length=False, volume=False)["Area"]
    for fid, area in face_area.items():
        assert cell_area[s.cell_data["face_id"] == fid].sum() == pytest.approx(area, rel=1e-12)
    np.testing.assert_array_equal(np.asarray(s.points), box.nodes[s.point_data["node_id"]])


def test_surface_normals_are_outward_and_sharp_at_cad_edges(box):
    s = grid.surface(box)
    normals = np.asarray(s.point_data["Normals"])
    expect = {1: (-1, 0, 0), 2: (1, 0, 0), 3: (0, -1, 0), 4: (0, 1, 0), 5: (0, 0, -1), 6: (0, 0, 1)}
    faces = s.cell_data["face_id"]
    tri = s.regular_faces
    for fid, n in expect.items():
        pts = np.unique(tri[faces == fid])
        np.testing.assert_allclose(normals[pts], np.tile(n, (len(pts), 1)), atol=1e-12)


def test_curved_face_is_curved():
    """Outer face of a quarter tube: the once-split TRI6 surface follows the arc through the mid-edge nodes."""
    r_in, r_out, length, n_theta = 0.5, 1.0, 0.8, 4
    mesh = quarter_tube(r_in, r_out, length, (2, n_theta, 3))
    outer = BOX_FACES["x1"]
    fine = grid.surface_arrays(mesh, faces=[outer], subdivide=1)
    coarse = grid.surface_arrays(mesh, faces=[outer], subdivide=0)
    a_fine = grid.surface_area(fine.points, fine.triangles)
    a_coarse = grid.surface_area(coarse.points, coarse.triangles)
    a_exact = 0.5 * np.pi * r_out * length
    dtheta = 0.5 * np.pi / n_theta
    # every flat piece lies in a chord strip, so the polyhedral areas are known exactly
    assert a_fine == pytest.approx(length * 2 * n_theta * 2 * r_out * np.sin(dtheta / 4), rel=1e-12)
    assert a_coarse == pytest.approx(length * n_theta * 2 * r_out * np.sin(dtheta / 2), rel=1e-12)
    err_fine, err_coarse = abs(a_fine - a_exact) / a_exact, abs(a_coarse - a_exact) / a_exact
    assert err_fine < 0.3 * err_coarse  # about 4x smaller: chord error falls with the square of the arc
    assert err_fine < 2e-3
    # the whole tube: polyhedron through all boundary nodes (2 n_theta chords per arc), exact
    s = grid.surface(mesh)
    chords = 2 * n_theta * np.sin(dtheta / 4)  # per unit radius, per arc
    caps = 2 * 0.5 * (r_out**2 - r_in**2) * 2 * n_theta * np.sin(dtheta / 2)
    assert s.area == pytest.approx(2 * chords * (r_in + r_out) * length + 2 * (r_out - r_in) * length + caps, rel=1e-12)
    analytic = 0.5 * np.pi * (r_in + r_out) * length + 2 * (r_out - r_in) * length + 0.5 * np.pi * (r_out**2 - r_in**2)
    assert s.area == pytest.approx(analytic, rel=4e-3)  # 4 elements per quarter circle


def test_selection_by_face_and_body(box):
    s = grid.surface(box, faces=[BOX_FACES["x0"]])
    assert s.area == pytest.approx(SIZE[1] * SIZE[2], rel=1e-12)
    assert set(np.unique(s.cell_data["face_id"])) == {BOX_FACES["x0"]}
    assert grid.surface(box, bodies=[1]).area == pytest.approx(grid.surface(box).area)
    with pytest.raises(MeshError):
        grid.surface(box, faces=[99])
    with pytest.raises(InputError):
        grid.surface(box, bodies=[7])
    np.testing.assert_array_equal(grid.selected_nodes(box), np.arange(box.n_nodes))
    assert len(grid.selected_nodes(box, faces=[1])) == len(box.face_nodes([1]))


def test_cad_edges_are_the_box_edges(box):
    seg = grid.cad_edge_segments(box, np.arange(box.n_tris))
    length = np.linalg.norm(box.nodes[seg[:, 0]] - box.nodes[seg[:, 1]], axis=1).sum()
    assert length == pytest.approx(4 * sum(SIZE), rel=1e-12)
    # one face alone: its outline is an open boundary
    one = grid.cad_edge_segments(box, box.face_tris([BOX_FACES["z1"]]))
    assert np.linalg.norm(box.nodes[one[:, 0]] - box.nodes[one[:, 1]], axis=1).sum() == pytest.approx(2 * (SIZE[0] + SIZE[1]))


def test_element_edges_once_each(box):
    seg = grid.element_edge_segments(box, np.arange(box.n_tris))
    pairs = np.sort(seg, axis=1)
    assert len(np.unique(pairs, axis=0)) == len(pairs)
    # a closed triangulated surface has E = 3F / 2 edges; two segments per TRI6 edge
    assert len(seg) == 2 * (3 * box.n_tris // 2)


def test_linear_split_is_right_handed_and_exact():
    n_theta = 4
    mesh = quarter_tube(0.5, 1.0, 0.8, (2, n_theta, 3))
    sub = grid.linear_tets(mesh)
    x = mesh.nodes[sub]
    vol = np.einsum("ij,ij->i", np.cross(x[:, 1] - x[:, 0], x[:, 2] - x[:, 0]), x[:, 3] - x[:, 0]) / 6
    assert sub.shape == (8 * mesh.n_tets, 4)
    assert vol.min() > 0
    g = grid.to_grid(mesh)
    # the 8 linear pieces and VTK's quadratic-tet volumes agree closely on a curved mesh
    assert vol.sum() == pytest.approx(g.compute_cell_sizes(length=False, area=False)["Volume"].sum(), rel=1e-3)
    # the pieces fill the prism over the cap polygon through the boundary nodes exactly
    cap = 0.5 * (1.0 - 0.25) * 2 * n_theta * np.sin(0.5 * np.pi / n_theta / 2)
    assert vol.sum() == pytest.approx(cap * 0.8, rel=1e-12)
