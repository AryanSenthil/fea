"""An element size above a tenth of the part is used, and a mesh that did not reach its size says so and names why."""

from __future__ import annotations

import dataclasses

import measure_node_counts
import pytest
import test_gmsh_parts as parts

import fea.mesh.generate as generate
from fea.commands._meshio import ESTIMATE_RANGE
from fea.core.study import MeshRecipe
from fea.mesh.recipes import GMSH_POINT_SIZE, expected_nodes, resolve_recipe
from fea.mesh.size_check import SIZE_REACHED, size_missed


@pytest.fixture(scope="module")
def solids(tmp_path_factory):
    """A cube of 10 mm, a flat block, and the plate, tube and bracket of the other mesh tests."""
    folder = tmp_path_factory.mktemp("size_asked")
    made = {n: parts.make_model(parts.box_shape(*size), folder, n) for n, size in (("cube", (10.0, 10.0, 10.0)), ("block", (60.0, 30.0, 6.0)))}
    return made | {"plate": parts.make_model(parts.plate_with_hole(), folder, "plate"), "tube": parts.make_model(parts.tube_shape(29.0), folder, "tube"),
                   "bracket": parts.make_model(parts.l_shape_fillet(), folder, "bracket")}


def sized(size, **more) -> MeshRecipe:
    return MeshRecipe(fidelity="custom", size=size, **more)


def median(mesh) -> float:
    return mesh.meta["quality"]["measures"]["edge_length"]["percentiles"]["p50"]


# ------------------------------------------------------------------------------------------------ the size is used
def test_a_size_above_a_tenth_of_the_part_is_used(solids):
    """All three sizes gave one and the same mesh of 1,134 elements: Gmsh's own size at the CAD points, a tenth of the diagonal, won."""
    made = [generate.generate_mesh(solids["cube"], sized(s)) for s in (0.0025, 0.005, 0.010)]
    tets = [m.n_tets for m in made]
    assert tets[0] > 2 * tets[1] > 4 * tets[2] and tets[0] < 700
    for mesh, size in zip(made, (0.0025, 0.005, 0.010), strict=True):
        assert SIZE_REACHED[0] * size < median(mesh) < SIZE_REACHED[1] * size
        assert size_missed(mesh.meta, solids["cube"]) is None


def test_only_the_recipes_whose_mesh_changed_have_a_new_id(solids, monkeypatch):
    """``GMSH_POINT_SIZE`` out of reach gives the id of the time before the size was used."""
    model = solids["block"]
    tenth = GMSH_POINT_SIZE * model_diagonal(model)
    recipes = {"quick": MeshRecipe(fidelity="quick"), "accurate": MeshRecipe(fidelity="accurate"), "below": sized(0.99 * tenth), "above": sized(1.01 * tenth), "whole": sized(10 * tenth)}
    now = {n: generate.mesh_id_for(model, resolve_recipe(model, r)) for n, r in recipes.items()}
    monkeypatch.setattr(generate, "GMSH_POINT_SIZE", 1e9)
    before = {n: generate.mesh_id_for(model, resolve_recipe(model, r)) for n, r in recipes.items()}
    assert {n for n in recipes if now[n] != before[n]} == {"above", "whole"}


def model_diagonal(model) -> float:
    lo, hi = model.bbox[:3], model.bbox[3:]
    return sum((b - a) ** 2 for a, b in zip(lo, hi, strict=True)) ** 0.5


# ------------------------------------------------------------------------------------------------ the expected nodes
@pytest.mark.parametrize("name", ["cube", "block", "plate", "tube", "bracket"])
def test_the_expected_nodes_agree_with_the_mesh_from_a_fiftieth_of_the_part_to_the_whole(solids, name):
    model = solids[name]
    whole = model_diagonal(model)
    for share in (0.02, 0.05, 0.1, 0.2, 0.5, 1.0):
        recipe = sized(share * whole)
        ratio = expected_nodes(model, resolve_recipe(model, recipe)) / generate.generate_mesh(model, recipe).n_nodes
        assert ESTIMATE_RANGE[0] < ratio < ESTIMATE_RANGE[1], (name, share, ratio)


def test_the_script_that_measures_the_node_counts_reads_real_meshes(solids):
    """Its numbers are what a correction of the constants would be based on."""
    counts = [measure_node_counts.count(solids["cube"], share) for share in (0.06, 0.08, 0.5)]
    assert [c.nodes for c in counts] == sorted((c.nodes for c in counts), reverse=True)
    assert all(ESTIMATE_RANGE[0] < c.ratio < ESTIMATE_RANGE[1] for c in counts)
    assert measure_node_counts.count(solids["cube"], 0.06, most=100) is None
    # made of the two terms with known factors, the fit gives the factors back; the coarse mesh is left out
    known = [dataclasses.replace(c, nodes=7.0 * c.volume / c.size**3 + 3.0 * c.area / c.size**2) for c in counts[:2]]
    assert measure_node_counts.fit([*known, counts[2]]) == pytest.approx((7.0, 3.0))


# ------------------------------------------------------------------------------------------------ what is said
def record(model, recipe, *, edge: float, nodes: int, options=None) -> dict:
    """What ``size_missed`` reads of a mesh, with a typical edge and a node count of our choice."""
    return {"recipe": recipe.model_dump(mode="json"), "resolved": resolve_recipe(model, recipe).model_dump(mode="json"), "counts": {"nodes": nodes},
            "quality": {"measures": {"edge_length": {"percentiles": {"p50": edge}}}}, "gmsh_options": options or {}}


def test_a_level_without_a_size_and_a_size_that_was_reached_say_nothing(solids):
    model = solids["cube"]
    assert size_missed(record(model, MeshRecipe(fidelity="quick"), edge=1e-6, nodes=10**6), model) is None
    for edge in (0.0013, 0.0025, 0.0049):
        assert size_missed(record(model, sized(0.0025), edge=edge, nodes=500), model) is None


def test_the_reasons_are_named_when_the_shape_or_the_recipe_explains_the_smaller_elements(solids):
    tube, block = solids["tube"], solids["block"]
    mesh = generate.generate_mesh(tube, sized(0.030))
    said = size_missed(mesh.meta, tube)
    assert said.explained and said.text.startswith("The typical element edge is ") and "where 30 mm was asked for: " in said.text
    assert "round faces get 16 elements around a full circle" in said.text and "narrower than one element (down to about 1.01 mm)" in said.text
    said = size_missed(record(block, sized(0.003, refinements=[{"faces": {"by": "id", "ids": [1]}, "size": 0.0005}]), edge=0.0008, nodes=5000), block)
    assert said.explained and said.text.endswith("where 3 mm was asked for: smaller elements were asked for on some faces or around points.")
    alone = size_missed(record(block, sized(0.030), edge=0.010, nodes=100), None)  # the part was deleted
    assert alone.explained and "no longer stored" in alone.text


def test_small_elements_that_nothing_explains_are_a_warning(solids):
    """The fault this module was written for, without looking at the option that caused it: a tenth of the diagonal instead of 10 mm."""
    cube, block = solids["cube"], solids["block"]
    said = size_missed(record(cube, sized(0.010), edge=0.0017, nodes=2085), cube)
    assert not said.explained and "do not explain it" in said.text and "2,085" in said.text
    said = size_missed(record(block, sized(0.030), edge=0.0067, nodes=40_000), block)  # narrow faces, but far too many nodes for them
    assert not said.explained and "40,000" in said.text
    said = size_missed(record(cube, sized(0.0025), edge=0.009, nodes=20), cube)
    assert not said.explained and "not reached" in said.text


def test_a_mesh_from_before_the_fix_and_the_raw_option_are_told_apart(solids):
    cube = solids["cube"]
    old = {"Mesh.MeshSizeFromPoints": 1.0}
    said = size_missed(record(cube, sized(0.010), edge=0.0017, nodes=2085, options=old), cube)
    assert not said.explained and "from an earlier version" in said.text and "1.73 mm" in said.text and "10 mm was not used" in said.text
    assert size_missed(record(cube, sized(0.0015), edge=0.0015, nodes=2500, options=old), cube) is None  # below a tenth it was used
    raw = sized(0.010, extra={"gmsh_options": {"Mesh.MeshSizeFromPoints": 1}})
    mesh = generate.generate_mesh(cube, raw)
    said = size_missed(mesh.meta, cube)
    assert said.explained and "raw option Mesh.MeshSizeFromPoints" in said.text and mesh.n_tets > 1000
