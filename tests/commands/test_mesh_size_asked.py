"""The mesh commands about a size: used, or said not to be; estimated for any size; and shown as the name of the mesh."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest
from mesh_shop import _module, go

import fea.commands._meshio as meshio
import fea.commands.mesh  # noqa: F401 - registers the commands
from fea.core.workspace import Workspace
from fea.mesh.recipes import ResolvedRecipe


@pytest.fixture(scope="module")
def shop(tmp_path_factory):
    """A cube of 10 mm, a block of 60 x 30 x 6 mm and the 1 mm tube."""
    pytest.importorskip("OCP")
    parts, folder = _module("geometry", "test_importer_parts"), tmp_path_factory.mktemp("size_asked")
    ws, ids = Workspace(folder / "ws").ensure(), {}
    shapes = {"cube": parts.box(10.0, 10.0, 10.0), "block": parts.box(60.0, 30.0, 6.0), "tube": _module("mesh", "test_gmsh_parts").tube_shape(29.0)}
    for name, shape in shapes.items():
        ids[name] = go(ws, "geometry.import", path=str(parts.write_step(shape, folder / f"{name}.step", product_name=name).resolve())).geometry_id
    return ws, ids


def test_the_plan_agrees_with_the_mesh_for_sizes_up_to_the_whole_part(shop):
    ws, ids = shop
    for name, sizes in {"cube": ("0.5 mm", "2.5 mm", "10 mm"), "block": ("1.5 mm", "10 mm", "60 mm"), "tube": ("3 mm", "20 mm", "90 mm")}.items():
        for size in sizes:
            args = {"geometry_id": ids[name], "fidelity": "custom", "size": size}
            plan, made = go(ws, "mesh.plan", **args), go(ws, "mesh.generate", **args)
            assert meshio.ESTIMATE_RANGE[0] < plan.estimate.nodes / made.counts.nodes < meshio.ESTIMATE_RANGE[1], (name, size, plan.estimate.nodes, made.counts.nodes)
    assert "0.3 to 2.5 times the real count" in plan.estimate.basis


def test_a_size_that_the_shape_does_not_allow_is_a_note_in_every_answer(shop):
    ws, ids = shop
    made = go(ws, "mesh.generate", geometry_id=ids["tube"], fidelity="custom", size="30 mm")
    (note,) = [n for n in made.notes if "30 mm was asked for" in n]
    assert "round faces get 16 elements around a full circle" in note and not [w for w in made.warnings if "asked for" in w]
    assert note in go(ws, "mesh.info", mesh_id=made.mesh_id).notes
    assert not [n for n in go(ws, "mesh.generate", geometry_id=ids["cube"], fidelity="custom", size="5 mm").notes if "was asked for" in n]


def test_a_mesh_stored_while_the_size_was_not_used_is_told_and_not_served(shop, monkeypatch):
    ws, ids = shop
    args = {"geometry_id": ids["cube"], "fidelity": "custom", "size": "8 mm"}
    options = ResolvedRecipe.gmsh_number_options
    with monkeypatch.context() as before:  # the option as it was, which also gives the id as it was
        before.setattr(ResolvedRecipe, "gmsh_number_options", lambda self, s: options(self, s) | {"Mesh.MeshSizeFromPoints": 1.0})
        old = go(ws, "mesh.generate", **args)
    (said,) = [w for w in old.warnings if "8 mm" in w]
    assert "was not used" in said and "earlier version" in said and "mesh.generate with the same arguments" in said
    new = go(ws, "mesh.generate", **args)
    assert not new.reused and new.mesh_id != old.mesh_id and new.counts.elements < old.counts.elements / 5 and new.warnings == []
    assert said in go(ws, "mesh.info", mesh_id=old.mesh_id).warnings  # the old one can still be looked up


def test_a_mesh_made_with_a_size_is_called_by_it_in_lists_and_pictures(shop):
    ws, ids = shop
    sized = go(ws, "mesh.generate", geometry_id=ids["block"], size="3 mm")  # the level left out, which is 'accurate'
    level = go(ws, "mesh.generate", geometry_id=ids["block"], fidelity="quick")
    names = {m.mesh_id: m.fidelity for m in go(ws, "mesh.list").meshes}
    assert names[sized.mesh_id] == "3 mm" and names[level.mesh_id] == "quick"
    for made, name in ((sized, "3 mm mesh"), (level, "quick mesh")):
        assert f"block, {name}: " in go(ws, "mesh.render", mesh_id=made.mesh_id).description


def test_the_limit_for_a_poor_element_comes_from_the_quality_check():
    """With another limit in ``QualityThresholds`` the texts of both answers follow it."""
    code = ("from fea.mesh.quality import QualityThresholds as Q\n"
            "Q.model_fields['poor_scaled_jacobian'].default = 0.37\nQ.model_rebuild(force=True)\n"
            "import fea.commands._meshio as io, fea.commands.mesh as mesh\n"
            "print(*(m.model_fields['poor_elements'].description for m in (io.QualitySummary, mesh.QualityOutput)), sep='|')\n")
    said = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=120, cwd=Path(__file__).parents[2]).stdout.strip().split("|")
    assert len(said) == 2 and all("below 0.37" in text for text in said)
