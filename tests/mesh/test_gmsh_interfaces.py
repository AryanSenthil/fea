"""Gmsh meshes of several bodies: shared interface nodes or not, body ids, split faces, glued bodies."""

from __future__ import annotations

import importlib.util

import numpy as np
import pytest

pytest.importorskip("OCP")
if importlib.util.find_spec("gmsh") is None:  # looked up, never imported: Gmsh must not load beside OCP
    pytest.skip("gmsh is not installed", allow_module_level=True)

import test_gmsh_parts as parts  # noqa: E402

from fea.core.errors import MeshError  # noqa: E402
from fea.core.study import MeshRecipe  # noqa: E402
from fea.mesh.generate import generate_mesh  # noqa: E402

MM = parts.MM
SIZE = 0.004
CUBE_VOLUME = (parts.CUBE * MM) ** 3
CUBE_FACE = (parts.CUBE * MM) ** 2
PLANE_TOL = 1.0e-9  # metres: a node counts as on the interface plane within this


def faces_at(model, axis: int, value_mm: float) -> list[int]:
    """Ids of the planar faces lying in the plane ``axis = value_mm``, ordered by body."""
    found = [f for f in model.faces if abs(f.bbox[axis] - value_mm * MM) < 1e-9 and abs(f.bbox[axis + 3] - value_mm * MM) < 1e-9]
    return [f.id for f in sorted(found, key=lambda f: f.body)]


def nodes_on_plane(mesh, axis: int, value_mm: float) -> int:
    return int((np.abs(mesh.nodes[:, axis] - value_mm * MM) < PLANE_TOL).sum())


def check_bodies_and_faces(model, mesh) -> None:
    """Contract, body volumes and face areas against the CAD (flat faces: exact to rounding)."""
    mesh.validate()
    assert (mesh.corner_volumes() > 0).all()
    assert mesh.body_ids().tolist() == [b.id for b in model.bodies]
    assert mesh.face_ids().tolist() == [f.id for f in model.faces]
    for body in model.bodies:
        assert parts.mesh_volume(mesh, body.id) == pytest.approx(body.volume, rel=1e-12)
    for face in model.faces:
        assert parts.face_area(mesh, face.id) == pytest.approx(face.area, rel=1e-12), face.id
        # a triangle's parent tetrahedron lies in the body that owns the face
        assert (mesh.tet_body[mesh.tri_tet[mesh.face_tris(face.id)]] == face.body).all()


def test_conformal_interfaces_share_nodes_and_keep_two_bodies():
    model = parts.model("two_boxes")
    mesh = parts.mesh("two_boxes", size=SIZE)  # conformal_interfaces is on by default
    check_bodies_and_faces(model, mesh)
    left, right = faces_at(model, 0, parts.CUBE)
    assert mesh.meta["conformal"] is True and mesh.meta["interfaces"] == [[left, right]]
    shared = mesh.face_nodes(left)
    assert np.array_equal(shared, mesh.face_nodes(right))  # the very same nodes on both sides
    assert nodes_on_plane(mesh, 0, parts.CUBE) == shared.size  # and no second layer of nodes in that plane
    # one triangle per side, facing each other
    assert len(mesh.face_tris(left)) == len(mesh.face_tris(right))
    assert np.allclose(mesh.tri_areas_normals(mesh.face_tris(left))[1], (1, 0, 0))
    assert np.allclose(mesh.tri_areas_normals(mesh.face_tris(right))[1], (-1, 0, 0))
    # tetrahedra of the two bodies meet in those nodes
    for body in (1, 2):
        assert np.isin(shared, mesh.tets[mesh.tet_body == body]).all()


def test_without_conformal_interfaces_the_bodies_share_no_node():
    model = parts.model("two_boxes")
    mesh = parts.mesh("two_boxes", size=SIZE, conformal_interfaces=False)
    check_bodies_and_faces(model, mesh)
    left, right = faces_at(model, 0, parts.CUBE)
    assert mesh.meta["conformal"] is False and mesh.meta["interfaces"] == []
    a, b = mesh.face_nodes(left), mesh.face_nodes(right)
    assert np.intersect1d(a, b).size == 0
    assert nodes_on_plane(mesh, 0, parts.CUBE) == a.size + b.size
    assert np.intersect1d(mesh.tets[mesh.tet_body == 1], mesh.tets[mesh.tet_body == 2]).size == 0


def test_an_interface_that_covers_part_of_a_face_splits_it_without_losing_its_id():
    model = parts.model("box_on_box")
    mesh = parts.mesh("box_on_box", size=SIZE)
    check_bodies_and_faces(model, mesh)  # includes: the slab's whole top face still has its full 1600 mm^2
    slab_top, cube_bottom = faces_at(model, 2, 10.0)
    assert mesh.meta["interfaces"] == [[slab_top, cube_bottom]]
    under_cube, slab_nodes = mesh.face_nodes(cube_bottom), mesh.face_nodes(slab_top)
    assert np.isin(under_cube, slab_nodes).all() and under_cube.size < slab_nodes.size
    # the part of the slab's top face under the cube is meshed with the cube's own triangles
    cube_tris = np.sort(mesh.tris[mesh.face_tris(cube_bottom)], axis=1)
    slab_tris = np.sort(mesh.tris[mesh.face_tris(slab_top)], axis=1)
    both = np.vstack([cube_tris, slab_tris])
    assert np.unique(both, axis=0).shape[0] == slab_tris.shape[0]
    assert nodes_on_plane(mesh, 2, 10.0) == slab_nodes.size


def test_glued_bodies_keep_their_shared_face_once_on_the_owning_body():
    model = parts.model("glued_boxes")
    assert len(model.faces) == 11  # 6 + 6 - 1: the .brep itself has one face between the solids
    (shared,) = faces_at(model, 0, parts.CUBE)
    assert sum(shared in body.face_ids for body in model.bodies) == 2
    owner = next(f.body for f in model.faces if f.id == shared)
    assert owner == 1  # the lower body id owns it
    mesh = parts.mesh("glued_boxes", size=SIZE)
    check_bodies_and_faces(model, mesh)
    assert mesh.meta["shared_faces"] == [shared] and mesh.meta["interfaces"] == []
    assert np.allclose(mesh.tri_areas_normals(mesh.face_tris(shared))[1], (1, 0, 0))  # out of body 1
    nodes = mesh.face_nodes(shared)
    assert nodes_on_plane(mesh, 0, parts.CUBE) == nodes.size
    for body in (1, 2):
        assert np.isin(nodes, mesh.tets[mesh.tet_body == body]).all()
    # a face that is already shared cannot be un-shared: the switch changes nothing here
    apart = parts.mesh("glued_boxes", size=SIZE, conformal_interfaces=False)
    assert apart.content_hash() == mesh.content_hash()


def test_overlapping_bodies_are_refused_when_interfaces_must_be_conformal():
    shape = parts.compound(parts.box_shape(20, 20, 20), parts.box_shape(20, 20, 20, origin=(15.0, 0.0, 0.0)))
    model = parts.make_model(shape, parts.parts_dir(), "overlapping_boxes")
    with pytest.raises(MeshError) as err:
        generate_mesh(model, MeshRecipe(size=SIZE))
    assert err.value.code == "bodies_overlap"
    assert err.value.details["log"]  # Gmsh's own messages come with the error
