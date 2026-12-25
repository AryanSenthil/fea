"""Smaller elements around a point, the fTetWild envelope, and the promise that other recipes keep their meshes.

``golden_meshes.json`` holds the ids and array hashes that the code gave before point sizes and the envelope existed
(``write_golden_meshes.py`` beside this file writes it, and says when to run it).
"""

from __future__ import annotations

import json

import numpy as np
import pytest
import test_gmsh_parts as parts
import write_golden_meshes as golden

from fea.core.errors import InputError, MeshError
from fea.core.study import MeshRecipe
from fea.mesh import tetwild
from fea.mesh.generate import POINT_SIZE_REACHED, generate_mesh, mesh_id_for, point_size_report
from fea.mesh.recipes import POINT_SIZE_GRADING, resolve_recipe
from fea.mesh.surface import tessellate_model
from fea.mesh.tetwild import (
    SIZING_GRID_POINTS,
    _sizing_field,
    agreed_envelope,
    generate_mesh_tetwild,
)

GOLDEN = json.loads(golden.FILE.read_text(encoding="utf-8"))
MM = parts.MM
FAR = 0.005  # m, the size away from the point
#: The sphere against the same sphere of a part meshed at the fine size throughout: measured within 4.6 percent.
SAME_AS_GLOBAL = 0.08
#: On the curved outside of the tube, in its bore, on its rim and inside its wall (mm).
ON_TUBE = {"outside": (30, 0, 20), "bore": (0, 20, 20), "rim": (0, 30, 40), "wall": (-25, 0, 20)}


def at(point_mm, size, radius=None):
    return {"point": [c * MM for c in point_mm], "size": size * MM, "radius": None if radius is None else radius * MM}


# ------------------------------------------------------------------------------------ recipes without the new fields
def test_the_stored_meshes_are_of_the_installed_meshers():
    """An upgrade of a mesher fails here until ``write_golden_meshes.py --write`` was run; the two checks below used to be skipped."""
    assert {name: GOLDEN[name] for name in golden.MESHERS} == golden.versions()
    assert set(GOLDEN["meshes"]) == set(golden.RECIPES) and set(GOLDEN["tetwild"]) == set(golden.TETWILD_ENVELOPES)


@pytest.mark.parametrize("name", list(GOLDEN["meshes"]))
def test_a_recipe_without_the_new_fields_gives_the_mesh_it_gave_before(name):
    assert golden.gmsh_entry(name) == GOLDEN["meshes"][name]


def test_ids_of_the_fallback_mesher():
    plain = MeshRecipe(size=FAR)
    assert golden.tetwild_id(plain, None) == GOLDEN["tetwild"]["default"]
    assert golden.tetwild_id(plain, 2e-5) == GOLDEN["tetwild"]["envelope"]
    # in the recipe it is the same request as with the argument, and another one than without
    assert golden.tetwild_id(MeshRecipe(size=FAR, envelope=2e-5), None) == GOLDEN["tetwild"]["envelope"] != GOLDEN["tetwild"]["default"]
    assert golden.tetwild_id(MeshRecipe(size=FAR, envelope=3e-5), None) not in GOLDEN["tetwild"].values()


def test_the_stored_meshes_are_written_again_only_for_other_meshers(tmp_path, monkeypatch, capsys):
    file, changed = tmp_path / "golden.json", json.loads(json.dumps(GOLDEN))
    changed["meshes"]["tube_sized"]["arrays"] = "0"
    file.write_text(json.dumps(GOLDEN), encoding="utf-8")
    monkeypatch.setattr(golden, "golden", lambda: changed)
    assert golden.main(["--write"], file) == 1 and json.loads(file.read_text(encoding="utf-8")) == GOLDEN
    assert "meshes/tube_sized differs" in capsys.readouterr().out
    changed["gmsh"] = "9.9.9"
    assert golden.main([], file) == 1 and json.loads(file.read_text(encoding="utf-8")) == GOLDEN
    assert golden.main(["--write"], file) == 0 and json.loads(file.read_text(encoding="utf-8")) == changed
    assert golden.main([], file) == 0


def test_either_field_changes_the_mesh_id():
    model = parts.model("tube")
    recipes = [MeshRecipe(size=FAR), MeshRecipe(size=FAR, envelope=1e-5), MeshRecipe(size=FAR, envelope=2e-5),
               MeshRecipe(size=FAR, point_sizes=[at((30, 0, 20), 1)]), MeshRecipe(size=FAR, point_sizes=[at((30, 0, 20), 1, 2)]),
               MeshRecipe(size=FAR, point_sizes=[at((30, 0, 21), 1)]), MeshRecipe(size=FAR, point_sizes=[at((30, 0, 20), 6)])]
    assert len({mesh_id_for(model, resolve_recipe(model, r)) for r in recipes}) == len(recipes)


# ----------------------------------------------------------------------------------------------- the size is reached
@pytest.mark.parametrize("where", list(ON_TUBE))
def test_the_size_at_a_point_is_that_of_a_part_meshed_so_throughout(where):
    model, size, radius = parts.model("tube"), 1.5, 4.5
    recipe = MeshRecipe(size=FAR, point_sizes=[at(ON_TUBE[where], size, radius)])
    mesh, coarse, fine = (generate_mesh_once(r) for r in (recipe, MeshRecipe(size=FAR), MeshRecipe(size=size * MM)))
    told, reference = mesh.meta["point_sizes"][0], point_size_report(fine, resolve_recipe(model, recipe))[0]
    print(f"[measured] {where}: mean edge / asked {told['mean_edge'] / size / MM:.3f}, whole part {reference['mean_edge'] / size / MM:.3f}")
    assert told["reached"] and told["n_edges"] > 50
    assert told["mean_edge"] == pytest.approx(reference["mean_edge"], rel=SAME_AS_GLOBAL)
    assert not point_size_report(coarse, resolve_recipe(model, recipe))[0]["reached"]  # the measure can tell
    assert mesh.n_tets < 0.2 * fine.n_tets and mesh.meta["quality"]["n_invalid"] == 0


_ONCE: dict[str, object] = {}


def generate_mesh_once(recipe: MeshRecipe):
    key = recipe.model_dump_json()
    if key not in _ONCE:
        _ONCE[key] = generate_mesh(parts.model("tube"), recipe)
    return _ONCE[key]


def test_elements_grow_back_outside_the_sphere():
    mesh = generate_mesh_once(MeshRecipe(size=FAR, point_sizes=[at(ON_TUBE["outside"], 1.5, 4.5)]))
    coarse = generate_mesh_once(MeshRecipe(size=FAR))
    x = mesh.nodes[mesh.tets[:, :4]]
    size, away = np.linalg.norm(x[:, 1] - x[:, 0], axis=1), np.linalg.norm(x.mean(axis=1) - np.multiply(ON_TUBE["outside"], MM), axis=1)
    y = coarse.nodes[coarse.tets[:, :4]]
    usual = np.linalg.norm(y[:, 1] - y[:, 0], axis=1).mean()
    assert size[away < 0.0045].mean() < size[(away > 0.007) & (away < 0.011)].mean() < size[away > 0.03].mean()
    assert size[away > 0.03].mean() == pytest.approx(usual, rel=0.05)


# ------------------------------------------------------------------------------------- points that cannot do anything
def test_a_point_outside_the_part():
    model = parts.model("tube")
    with pytest.raises(InputError, match="outside the geometry's bounding box") as caught:
        resolve_recipe(model, MeshRecipe(size=FAR, point_sizes=[at((60, 0, 20), 1, 5)]))
    assert caught.value.code == "point_size_outside"
    resolve_recipe(model, MeshRecipe(size=FAR, point_sizes=[at((34, 0, 20), 1, 5)]))  # the sphere still reaches the part
    # in the bore: inside the bounding box, so only the finished mesh can tell
    told = generate_mesh(model, MeshRecipe(size=FAR, point_sizes=[at((0, 0, 20), 1, 3)])).meta["point_sizes"][0]
    assert told["n_edges"] == 0 and not told["reached"] and "outside the material" in told["message"]


def test_a_point_size_that_is_not_smaller_says_so():
    model = parts.model("tube")
    resolved = resolve_recipe(model, MeshRecipe(size=FAR, point_sizes=[at((30, 0, 20), 6)]))
    assert any("changes nothing" in n for n in resolved.notes) and resolved.point_sizes[0].transition == 0.0
    fine = resolve_recipe(model, MeshRecipe(size=FAR, point_sizes=[at((30, 0, 20), 0.1)]))
    assert fine.min_size == pytest.approx(1e-4) and POINT_SIZE_REACHED < 2.0


# --------------------------------------------------------------------------------------------------------- fTetWild
def test_the_envelope_is_given_once():
    recipe = MeshRecipe(envelope="0.02 mm")
    assert agreed_envelope(None, MeshRecipe()) is None and agreed_envelope("0.03 mm", MeshRecipe()) == pytest.approx(3e-5)
    assert agreed_envelope(None, recipe) == pytest.approx(2e-5) == agreed_envelope("20 um", recipe)
    for envelope, asked in ((3e-5, recipe), (None, MeshRecipe(envelope=2e-5, extra={"tetwild_envelope_rel": 1e-3}))):
        with pytest.raises(InputError, match="given twice"):
            agreed_envelope(envelope, asked)
    with pytest.raises(InputError, match="given twice"):
        generate_mesh_tetwild(parts.model("tube"), recipe, envelope=3e-5)


@pytest.mark.parametrize("where", ["outside", "wall"])
def test_ftetwild_makes_smaller_elements_around_a_point(where):
    """Every run differs. Five runs at each place: the mean edge in the sphere was 0.90 to 1.01 times the size asked for (standard deviation
    0.03 at most), and the mean edge far away 3.13 to 3.65 times that in the sphere (0.17 at most), so one mesh has room of five standard
    deviations. Without the point the edges in the sphere are about 3 times the size, so a point that is ignored fails here."""
    model, size, radius = parts.model("tube"), 1.5, 4.5
    mesh = generate_mesh_tetwild(model, MeshRecipe(size=0.006, point_sizes=[at(ON_TUBE[where], size, radius)], threads=4))
    mesh.validate()
    corners = mesh.tets[:, :4]
    pairs = np.unique(np.sort(np.concatenate([corners[:, [i, j]] for i in range(4) for j in range(i + 1, 4)]), axis=1), axis=0)
    a, b = mesh.nodes[pairs[:, 0]], mesh.nodes[pairs[:, 1]]
    length, away = np.linalg.norm(a - b, axis=1), np.linalg.norm(0.5 * (a + b) - np.multiply(ON_TUBE[where], MM), axis=1)
    inside, outside = length[away <= radius * MM], length[away > 0.02]
    print(f"[measured] {where}: {inside.mean() / MM:.2f} mm in the sphere ({inside.size} edges), {outside.mean() / MM:.2f} mm far from it")
    assert inside.size > 200 and inside.mean() < 1.3 * size * MM and outside.mean() > 2.5 * inside.mean()
    (told,) = mesh.meta["point_sizes"]
    assert told["reached"] and told["n_edges"] == inside.size and told["mean_edge"] == pytest.approx(inside.mean())
    assert mesh.meta["sizing_field"] is True


def test_ftetwild_is_given_a_smaller_size_around_a_point_than_was_asked_for(monkeypatch):
    """Its edges come out longer than its sizing field says; what is reported is held against the size that was asked for."""
    jobs = []

    def stop(tess, job, *args):
        jobs.append(job)
        raise MeshError("stopped by the test", code="stopped")

    monkeypatch.setattr(tetwild, "_run_in_worker", stop)
    with pytest.raises(MeshError, match="stopped by the test"):
        generate_mesh_tetwild(parts.model("tube"), MeshRecipe(size=0.006, point_sizes=[at((30, 0, 20), 1.5, 4.5), at((30, 0, 20), 7)]))
    ((point, size, radius),) = jobs[0]["point_targets"]  # the second is no smaller than the rest
    assert point == pytest.approx([0.03, 0.0, 0.02]) and size == pytest.approx(0.8 * 1.5 * MM) and radius == pytest.approx(4.5 * MM)
    assert tetwild.POINT_SIZE_FIELD == 0.8 and jobs[0]["size_m"] == pytest.approx(0.006)


def test_a_mesh_stored_with_the_plain_size_around_a_point_is_not_taken_for_a_new_one(monkeypatch):
    plain, point = MeshRecipe(size=FAR), MeshRecipe(size=FAR, point_sizes=[at((30, 0, 20), 1.5, 4.5)])
    now = [golden.tetwild_id(r, None) for r in (plain, point)]
    monkeypatch.setattr(tetwild, "POINT_SIZE_FIELD", 1.0)
    then = [golden.tetwild_id(r, None) for r in (plain, point)]
    assert now[0] == then[0] and now[1] != then[1]


def test_ftetwild_says_which_points_did_nothing():
    model = parts.model("tube")
    with pytest.raises(InputError) as caught:
        generate_mesh_tetwild(model, MeshRecipe(size=FAR, point_sizes=[at((60, 0, 20), 1, 5)]))
    assert caught.value.code == "point_size_outside"
    # in the bore, and one that is no smaller than the rest: neither can refine, and the second needs no sizing field
    mesh = generate_mesh_tetwild(model, MeshRecipe(size=0.01, point_sizes=[at((0, 0, 20), 2, 3), at((30, 0, 20), 12)], threads=4))
    empty, coarse = mesh.meta["point_sizes"]
    assert empty["n_edges"] == 0 and not empty["reached"] and "outside the material" in empty["message"]
    assert coarse["index"] == 1 and coarse["size"] == pytest.approx(0.012)


def test_the_sizing_field_does_not_miss_a_sphere_smaller_than_its_cells():
    tess = tessellate_model(parts.model("box"))
    point, size, radius = [0.0412, 0.0277, 0.0051], 2e-4, 3e-4
    grid, tets, values = _sizing_field(tess, [], 0.01, [(point, size, radius)])
    x = grid[tets]
    assert (np.einsum("ij,ij->i", np.cross(x[:, 1] - x[:, 0], x[:, 2] - x[:, 0]), x[:, 3] - x[:, 0]) > 0).all()
    away = np.linalg.norm(grid - point, axis=1)
    assert (away < radius).sum() >= 8 and values[away <= radius] == pytest.approx(size)
    assert values == pytest.approx(np.minimum(0.01, size + POINT_SIZE_GRADING * np.maximum(away - radius, 0.0)))
    assert _sizing_field(tess, [], 0.01, []) is None
    # many spheres: the grid stays within its limit
    many = [([0.001 * i, 0.0006 * i, 0.0001 * i], size, radius) for i in range(1, 60)]
    assert len(_sizing_field(tess, [], 0.01, many)[0]) <= SIZING_GRID_POINTS


def test_gmsh_says_it_has_no_envelope():
    model = parts.model("tube")
    assert any("fTetWild mesher only" in n for n in resolve_recipe(model, MeshRecipe(envelope=1e-5)).notes)


def test_ftetwild_uses_the_envelope_of_the_recipe():
    mesh = generate_mesh_tetwild(parts.model("box"), MeshRecipe(size=0.02, envelope=3e-4))
    assert mesh.meta["envelope_m"] == pytest.approx(3e-4)
