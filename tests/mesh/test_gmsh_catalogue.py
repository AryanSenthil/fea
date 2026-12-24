"""The real path end to end: a catalogue part written as STEP, imported by the geometry engine, meshed by Gmsh.

Skipped when the geometry engine's fixtures or store are not there. Uses the ``quick`` recipe (about a second each).
"""

from __future__ import annotations

import importlib.util

import numpy as np
import pytest

pytest.importorskip("OCP")
if importlib.util.find_spec("gmsh") is None:  # looked up, never imported: Gmsh must not load beside OCP
    pytest.skip("gmsh is not installed", allow_module_level=True)
catalog = pytest.importorskip("fea.geometry.fixtures.catalog")
store = pytest.importorskip("fea.geometry.store")

from fea.core.study import MeshRecipe  # noqa: E402
from fea.core.workspace import Workspace  # noqa: E402
from fea.mesh.generate import generate_mesh  # noqa: E402

PARTS = ("l_bracket", "thin_wall_box", "stepped_shaft", "heat_sink", "two_plate_assembly")
# quick recipe (8 elements per circle), curved elements, against the volume OpenCASCADE integrates for the part
VOLUME_REL_TOL = 1.0e-4
AREA_REL_TOL = 2.0e-3


@pytest.fixture(scope="module")
def imported(tmp_path_factory):
    """Each catalogue part written to STEP and imported into one workspace: ``name -> (fixture, model)``."""
    root = tmp_path_factory.mktemp("gmsh_catalogue")
    workspace = Workspace(root / "ws").ensure()
    out = {}
    for name in PARTS:
        fixture = catalog.build(name, root / "step")
        out[name] = (fixture, store.import_step(fixture.step_path, workspace))
    return out


@pytest.mark.parametrize("name", PARTS)
def test_catalogue_part_meshes_and_matches_its_cad(imported, name):
    fixture, model = imported[name]
    assert model.gate.passed
    mesh = generate_mesh(model, MeshRecipe(fidelity="quick"))
    mesh.validate()
    assert mesh.body_ids().tolist() == [b.id for b in model.bodies]
    assert mesh.face_ids().tolist() == [f.id for f in model.faces]  # every imported face found its Gmsh surface
    agreement = mesh.meta["cad_agreement"]
    assert agreement["volume"] == pytest.approx(fixture.volume, rel=VOLUME_REL_TOL)
    assert agreement["face_area_max_rel_error"] < AREA_REL_TOL
    assert mesh.meta["warnings"] == []
    if mesh.meta["quality"] is not None:
        assert mesh.meta["quality"]["n_invalid"] == 0


def test_the_two_plates_of_the_assembly_share_the_nodes_of_their_overlap(imported):
    _, model = imported["two_plate_assembly"]
    mesh = generate_mesh(model, MeshRecipe(fidelity="quick"))
    ((first, second),) = mesh.meta["interfaces"]
    owners = {f.id: f.body for f in model.faces}
    assert owners[first] != owners[second]
    for face in (first, second):
        assert (mesh.tet_body[mesh.tri_tet[mesh.face_tris(face)]] == owners[face]).all()
    # The plates overlap on part of each face: there the two faces have the very same triangles, one per side.
    tris_a = {tuple(sorted(t)) for t in mesh.tris[mesh.face_tris(first)].tolist()}
    tris_b = {tuple(sorted(t)) for t in mesh.tris[mesh.face_tris(second)].tolist()}
    common = tris_a & tris_b
    assert common and common != tris_a and common != tris_b
    shared_nodes = np.intersect1d(mesh.face_nodes(first), mesh.face_nodes(second))
    assert set(np.unique(list(common)).tolist()) <= set(shared_nodes.tolist())
    # and no node of one plate lies in the other plate's elements except through those shared nodes
    body_a, body_b = (np.unique(mesh.tets[mesh.tet_body == b]) for b in (owners[first], owners[second]))
    assert set(np.intersect1d(body_a, body_b).tolist()) == set(shared_nodes.tolist())
