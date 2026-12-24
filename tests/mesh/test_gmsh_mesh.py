"""Gmsh meshes of single bodies: contract validity, agreement with the CAD, mid-edge nodes, the size controls.

The parts are built with OCP in this process; Gmsh only ever runs in the worker process.
Meshes are small (a few thousand tetrahedra, about one second each) and shared between tests.
"""

from __future__ import annotations

import importlib.metadata
import importlib.util
import json
import re
import sys

import numpy as np
import pytest

pytest.importorskip("OCP")
if importlib.util.find_spec("gmsh") is None:  # looked up, never imported: Gmsh must not load beside OCP
    pytest.skip("gmsh is not installed", allow_module_level=True)

import test_gmsh_parts as parts  # noqa: E402

from fea.core.geometry import FacesById  # noqa: E402
from fea.core.mesh import TET_EDGES  # noqa: E402
from fea.core.study import LocalSize  # noqa: E402
from fea.fem.elemgeom import tet_geometry, tri_geometry  # noqa: E402
from fea.fem.shape import tet_rule_degree, tri_rule_degree  # noqa: E402

MM = parts.MM
SINGLE = {"box": {"size": 0.005}, "plate": {"size": 0.004}, "tube": {"size": 0.005}, "l": {"size": 0.004}}

# Curved TET10 against the exact CAD measures, at 4-5 mm elements and 16 elements per circle.
# Measured on these parts: volume within 2e-6, face areas within 2e-5. Flat-faced parts are exact to rounding.
VOLUME_REL_TOL = 2.0e-5
AREA_REL_TOL = 1.0e-4
EXACT_REL_TOL = 1.0e-12
ON_SURFACE_TOL = 1.0e-9  # metres: how far a curved-mesh node may sit from its cylinder (5e-8 of the radius)
BBOX_TOL = 1.0e-9  # metres


def radius_about(nodes: np.ndarray, centre_mm: tuple[float, float]) -> np.ndarray:
    """Distance of nodes from the z-parallel axis through ``centre_mm``."""
    return np.hypot(nodes[:, 0] - centre_mm[0] * MM, nodes[:, 1] - centre_mm[1] * MM)


@pytest.mark.parametrize("name", list(SINGLE))
def test_mesh_obeys_the_contract(name):
    model, mesh = parts.model(name), parts.mesh(name, **SINGLE[name])
    mesh.validate()
    assert (mesh.corner_volumes() > 0).all()
    points, weights = tet_rule_degree(4)
    _, wdet, _ = tet_geometry(mesh.nodes, mesh.tets, points, weights)
    assert (wdet > 0).all()  # the curved elements have a positive Jacobian at every quadrature point
    # compact 0-based numbering with no unused node
    assert np.array_equal(np.unique(mesh.tets), np.arange(mesh.n_nodes))
    assert (mesh.tet_body == 1).all()
    # every CAD face has triangles and every triangle a CAD face
    assert mesh.face_ids().tolist() == sorted(f.id for f in model.faces)
    assert np.isin(mesh.tri_face, [f.id for f in model.faces]).all()
    # metres: the node cloud fills the CAD bounding box
    assert np.abs(np.concatenate([mesh.nodes.min(axis=0), mesh.nodes.max(axis=0)]) - model.bbox).max() < BBOX_TOL
    # the boundary is closed: every outside tetrahedron face is a tagged triangle, once
    corners = np.sort(mesh.tets[:, parts.TET_FACE_CORNERS].reshape(-1, 3), axis=1)
    _, counts = np.unique(corners, axis=0, return_counts=True)
    assert int((counts == 1).sum()) == mesh.n_tris
    assert mesh.meta["counts"] == {"nodes": mesh.n_nodes, "tets": mesh.n_tets, "tris": mesh.n_tris, "bodies": 1,
                                   "faces": len(model.faces), "flipped_tets": 0, "dropped_nodes": 0}


@pytest.mark.parametrize("name", list(SINGLE))
def test_volume_and_every_face_area_match_the_cad(name):
    model, mesh = parts.model(name), parts.mesh(name, **SINGLE[name])
    flat = all(f.surface_type == "plane" for f in model.faces)
    volume_tol, area_tol = (EXACT_REL_TOL, EXACT_REL_TOL) if flat else (VOLUME_REL_TOL, AREA_REL_TOL)
    cad_volume = model.bodies[0].volume
    assert parts.mesh_volume(mesh) == pytest.approx(cad_volume, rel=volume_tol)
    for face in model.faces:
        assert parts.face_area(mesh, face.id) == pytest.approx(face.area, rel=area_tol), face.id
    # the same numbers are recorded with the mesh
    agreement = mesh.meta["cad_agreement"]
    assert agreement["volume"] == pytest.approx(parts.mesh_volume(mesh), rel=1e-12)
    assert agreement["volume_cad"] == pytest.approx(cad_volume, rel=1e-12)
    assert agreement["volume_rel_error"] < volume_tol and agreement["face_area_max_rel_error"] < area_tol
    assert mesh.meta["warnings"] == []


def test_analytic_volumes_of_the_test_parts():
    # guards the CAD side of the comparison above
    assert parts.model("tube").bodies[0].volume == pytest.approx(parts.TUBE_VOLUME, rel=1e-9)
    assert parts.model("plate").bodies[0].volume == pytest.approx(parts.PLATE_VOLUME, rel=1e-9)


def test_straight_mesh_has_mid_edge_nodes_at_edge_midpoints_in_contract_order():
    mesh = parts.mesh("tube", size=0.005, curved=False)
    mesh.validate()
    x = mesh.nodes[mesh.tets]
    mid = 0.5 * (x[:, TET_EDGES[:, 0]] + x[:, TET_EDGES[:, 1]])
    assert np.abs(x[:, 4:] - mid).max() < 1e-15  # metres; the part is 0.06 m across
    assert mesh.meta["curved"] is False and mesh.meta["gmsh_quality"]["min_det_jac_ratio"] == pytest.approx(1.0, abs=1e-9)
    # straight facets cut the corners of the tube, so its volume is short by far more than the curved tolerance
    short = 1.0 - parts.mesh_volume(mesh) / parts.TUBE_VOLUME
    assert 10 * VOLUME_REL_TOL < short < 2e-3


def test_curved_mesh_keeps_mid_edge_nodes_near_their_edges():
    mesh = parts.mesh("tube", **SINGLE["tube"])
    x = mesh.nodes[mesh.tets]
    a, b = x[:, TET_EDGES[:, 0]], x[:, TET_EDGES[:, 1]]
    offset = np.linalg.norm(x[:, 4:] - 0.5 * (a + b), axis=2) / np.linalg.norm(b - a, axis=2)
    assert offset.max() < 0.1  # a wrong node order would put some "mid" nodes a whole edge away
    assert offset.max() > 1e-3  # and the mesh really is curved


@pytest.mark.parametrize(
    ("name", "centre_mm"),
    [("tube", (0.0, 0.0)), ("plate", parts.HOLE_CENTRE), ("l", (parts.L_THICK + parts.L_FILLET,) * 2)],
)
def test_curved_mesh_puts_every_node_of_a_cylindrical_face_on_the_cylinder(name, centre_mm):
    model, mesh = parts.model(name), parts.mesh(name, **SINGLE[name])
    cylinders = parts.faces_of_type(model, "cylinder")
    assert cylinders
    for face in cylinders:
        r = radius_about(mesh.nodes[mesh.face_nodes(face.id)], centre_mm)
        assert np.abs(r - face.radius).max() < ON_SURFACE_TOL, (face.id, face.radius)


def test_straight_mesh_leaves_mid_edge_nodes_off_the_cylinder():
    model, mesh = parts.model("tube"), parts.mesh("tube", size=0.005, curved=False)
    for face in parts.faces_of_type(model, "cylinder"):
        tris = mesh.tris[mesh.face_tris(face.id)]
        corners = radius_about(mesh.nodes[np.unique(tris[:, :3])], (0.0, 0.0))
        mids = radius_about(mesh.nodes[np.unique(tris[:, 3:])], (0.0, 0.0))
        assert np.abs(corners - face.radius).max() < ON_SURFACE_TOL
        assert (face.radius - mids).max() > 1e-5  # the chord sags inside the circle by tens of micrometres


def test_triangle_normals_point_out_of_the_material():
    model, mesh = parts.model("tube"), parts.mesh("tube", **SINGLE["tube"])
    points, weights = tri_rule_degree(4)
    for face in model.faces:
        _, _, normal, xq = tri_geometry(mesh.nodes, mesh.tris[mesh.face_tris(face.id)], points, weights)
        if face.surface_type == "cylinder":
            radial = xq[..., :2] / np.linalg.norm(xq[..., :2], axis=-1, keepdims=True)
            along = np.einsum("...i,...i->...", normal[..., :2], radial)
            outer = face.radius > 0.5 * (parts.TUBE_INNER + parts.TUBE_OUTER) * MM
            assert (along > 0.99).all() if outer else (along < -0.99).all()
        else:
            top = face.centroid[2] > 0.5 * parts.TUBE_HEIGHT * MM
            assert np.allclose(normal, (0.0, 0.0, 1.0 if top else -1.0), atol=1e-9)


def test_quick_has_fewer_elements_than_accurate():
    quick, accurate = parts.mesh("plate", fidelity="quick"), parts.mesh("plate", fidelity="accurate")
    assert quick.n_tets < 0.5 * accurate.n_tets
    assert quick.meta["resolved"]["size"] > accurate.meta["resolved"]["size"]
    assert quick.meta["resolved"]["elements_per_circle"] < accurate.meta["resolved"]["elements_per_circle"]
    # the automatic choices are written down in plain words
    assert quick.meta["resolved"]["notes"] and accurate.meta["resolved"]["size_source"] == "bounding_box"


def test_refinement_gives_smaller_elements_on_the_named_face_only():
    model = parts.model("plate")
    hole = parts.faces_of_type(model, "cylinder")[0].id
    end = parts.plane_face(model, 0, 0.0).id
    base = parts.mesh("plate", size=0.006, elements_per_circle=6)
    fine = parts.mesh("plate", size=0.006, elements_per_circle=6,
                      refinements=[LocalSize(faces=FacesById(ids=[hole]), size="1.5 mm")])
    assert fine.meta["resolved"]["refinements"] == [{"face_ids": [hole], "size": 0.0015}]
    on_hole = parts.mean_edge_on_face(fine, hole)
    assert on_hole < 0.5 * parts.mean_edge_on_face(base, hole)
    assert 0.6 * 0.0015 < on_hole < 1.4 * 0.0015
    # 38 mm away, on the end face, the elements keep the global size
    assert parts.mean_edge_on_face(fine, end) == pytest.approx(parts.mean_edge_on_face(base, end), rel=0.25)
    assert fine.n_tets > base.n_tets


def test_wall_thickness_and_elements_through_thickness_set_the_size():
    mesh = parts.mesh("plate", fidelity="quick", extra={"wall_thickness": "10 mm", "elements_through_thickness": 4})
    resolved = mesh.meta["resolved"]
    assert resolved["size"] == pytest.approx(0.0025) and resolved["size_source"] == "wall_thickness"
    top = parts.plane_face(parts.model("plate"), 2, parts.BOX[2]).id
    assert 0.6 * 0.0025 < parts.mean_edge_on_face(mesh, top) < 1.3 * 0.0025
    # corner nodes inside the plate, away from both skins: at least three layers of elements fit through 10 mm
    z = mesh.nodes[np.unique(mesh.tets[:, :4]), 2] / (parts.BOX[2] * MM)
    assert ((z > 0.2) & (z < 0.8)).sum() > 100


def test_a_part_in_metres_gives_the_same_mesh_size_as_the_same_part_in_millimetres():
    from fea.core.study import MeshRecipe
    from fea.mesh.generate import generate_mesh

    metres = parts.make_model(parts.box_shape(0.1, 0.06, 0.01), parts.parts_dir(), "box_metres", unit_scale_to_m=1.0)
    in_m, in_mm = generate_mesh(metres, MeshRecipe(size=0.005)), parts.mesh("box", **SINGLE["box"])
    assert np.abs(np.concatenate([in_m.nodes.min(axis=0), in_m.nodes.max(axis=0)]) - parts.model("box").bbox).max() < BBOX_TOL
    assert in_m.n_tets == pytest.approx(in_mm.n_tets, rel=0.05)
    assert in_m.meta["gmsh_options"]["Mesh.MeshSizeMax"] == pytest.approx(0.005)
    assert in_mm.meta["gmsh_options"]["Mesh.MeshSizeMax"] == pytest.approx(5.0)  # the .brep's own unit


def test_meta_records_what_ran():
    mesh = parts.mesh("plate", **SINGLE["plate"])
    meta = mesh.meta
    json.dumps(meta)  # plain data all the way down
    assert meta["mesher"] == "gmsh" and meta["geometry_id"] == parts.model("plate").id
    assert meta["mesh_id"].startswith("mesh_") and meta["from_cache"] is False
    versions = meta["versions"]
    assert versions["gmsh"] == importlib.metadata.version("gmsh")
    assert re.fullmatch(r"\d+\.\d+\.\d+", versions["occ"])
    assert "OCC" in versions["build_info"] and versions["worker"] >= 1
    for stage in ("import", "sizes", "mesh_1d", "mesh_2d", "mesh_3d", "order_2", "quality", "extract", "write",
                  "worker_wall", "worker_startup", "convert", "measure", "quality_gate", "total"):
        assert meta["timings"][stage] >= 0.0, stage
    assert meta["recipe"]["size"] == 0.004 and meta["resolved"]["size"] == 0.004
    assert meta["resolved"]["threads"] == 8 and meta["resolved"]["threads_3d"] == 1  # deterministic by default
    assert meta["gmsh_options"]["Mesh.MeshSizeMax"] == pytest.approx(4.0)
    assert meta["curved"] is True
    quality = meta["gmsh_quality"]
    assert quality["min_det_jac"] > 0 and 0 < quality["min_det_jac_ratio"] <= 1 and quality["n_invalid"] == 0
    assert 0 < quality["sicn"]["min"] <= quality["sicn"]["mean"] <= quality["sicn"]["max"] <= 1
    assert 0 < quality["min_edge"] < quality["max_edge"] < 0.02  # metres
    assert meta["repair"] == [] and meta["interfaces"] == [] and meta["shared_faces"] == []


def test_gmsh_never_loads_in_this_process():
    parts.mesh("box", **SINGLE["box"])
    assert "OCP" in sys.modules  # the parts were built here
    assert "gmsh" not in sys.modules


# ------------------------------------------------------------- the quality gate
@pytest.mark.parametrize("name", list(SINGLE))
def test_the_certified_quality_gate_passes_and_its_report_is_stored_with_the_mesh(name):
    quality = pytest.importorskip("fea.mesh.quality")
    mesh = parts.mesh(name, **SINGLE[name])
    checks = quality.quality_checks(mesh)
    assert checks and not [c for c in checks if c.status == "fail"], [c.message for c in checks if c.status == "fail"]
    jacobian = next(c for c in checks if c.name == "mesh.jacobian")
    assert jacobian.status == "pass"  # every curved element has a certified positive Jacobian
    stored = mesh.meta["quality"]
    assert stored == quality.mesh_quality(mesh).model_dump(exclude={"timings"}, mode="json")
    assert stored["n_invalid"] == 0 and stored["n_tets"] == mesh.n_tets
    assert stored["volume"] == pytest.approx(mesh.meta["cad_agreement"]["volume"], rel=1e-12)


def test_the_quality_gate_can_be_switched_off_and_the_straight_mesh_is_marked():
    mesh = parts.mesh("box", size=0.005, curved=False, extra={"quality_gate": False})
    assert mesh.meta["quality"] is None and "quality_gate" not in mesh.meta["timings"]
    assert mesh.meta["curved"] is False and mesh.meta["resolved"]["quality_gate"] is False
    assert mesh.meta["gmsh_quality"]["min_det_jac"] > 0  # Gmsh's own check always runs
