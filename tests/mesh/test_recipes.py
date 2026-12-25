"""The fidelity dial: quick / accurate / custom resolve to concrete, recorded settings (no mesher needed)."""

from __future__ import annotations

import math

import pytest

from fea.core.errors import InputError
from fea.core.geometry import BodyInfo, FaceInfo, FacesById, FacesByPlane, GateReport, GeometryModel
from fea.core.study import LocalSize, MeshRecipe
from fea.mesh.recipes import (
    ASKED_WALL_NODES,
    DEFAULT_THREADS,
    FIDELITY_DEFAULTS,
    NODES_PER_TET,
    REPAIR_LADDER,
    TETS_PER_CUBE,
    estimate_wall_thickness,
    resolve_recipe,
    size_for_nodes,
    uniform_nodes,
)


def block_model(lx: float, ly: float, lz: float) -> GeometryModel:
    """A GeometryModel for an axis-aligned block (metres), written by hand: no CAD kernel involved."""
    dims = (lx, ly, lz)
    faces = []
    for axis in range(3):
        a, b = [d for i, d in enumerate(dims) if i != axis]
        for side in (0.0, dims[axis]):
            lo, hi = [0.0, 0.0, 0.0], list(dims)
            lo[axis] = hi[axis] = side
            centroid = [d / 2 for d in dims]
            centroid[axis] = side
            normal = [0.0, 0.0, 0.0]
            normal[axis] = -1.0 if side == 0.0 else 1.0
            faces.append(FaceInfo(id=len(faces) + 1, body=1, surface_type="plane", area=a * b, centroid=tuple(centroid),
                                  bbox=(*lo, *hi), normal=tuple(normal)))
    body = BodyInfo(id=1, volume=lx * ly * lz, centroid=(lx / 2, ly / 2, lz / 2), bbox=(0, 0, 0, lx, ly, lz),
                    face_ids=[f.id for f in faces])
    return GeometryModel(id="geo_block", name="block", source_path="block.step", source_sha256="0" * 64, length_unit="mm",
                         unit_scale_to_m=1e-3, bodies=[body], faces=faces, gate=GateReport(passed=True, checks=[]),
                         brep_path="block.brep", bbox=(0, 0, 0, lx, ly, lz))


CUBE = block_model(0.1, 0.1, 0.1)
PLATE = block_model(0.2, 0.1, 0.004)  # 4 mm plate
SHEET = block_model(1.0, 1.0, 0.001)  # 1 mm sheet, 1 m square


def test_wall_thickness_estimate_is_exact_for_a_thin_plate_and_a_third_for_a_cube():
    assert estimate_wall_thickness(CUBE) == pytest.approx(0.1 / 3, rel=1e-12)
    # 2V/A of a plate tends to its thickness: 4 mm plate -> 3.77 mm (edges counted in the area), within 6 %
    assert estimate_wall_thickness(PLATE) == pytest.approx(0.004, rel=0.06)


def test_quick_and_accurate_use_the_table_for_a_chunky_part():
    diagonal = math.sqrt(3) * 0.1
    for fidelity in ("quick", "accurate"):
        d = FIDELITY_DEFAULTS[fidelity]
        r = resolve_recipe(CUBE, MeshRecipe(fidelity=fidelity))
        assert r.size == pytest.approx(diagonal / d.bbox_divisions, rel=1e-12)  # cube: t/n is coarser than the bbox rule
        assert r.size_source == "bounding_box"
        assert r.min_size == pytest.approx(r.size * d.min_size_ratio, rel=1e-12)
        assert r.elements_per_circle == d.elements_per_circle
        assert r.wall_thickness_source == "estimated"
        assert r.model_diagonal == pytest.approx(diagonal, rel=1e-12)
        assert r.repair_ladder == list(REPAIR_LADDER)
        assert r.notes and "bounding-box diagonal" in r.notes[0]
    quick, accurate = (resolve_recipe(CUBE, MeshRecipe(fidelity=f)) for f in ("quick", "accurate"))
    assert quick.size > accurate.size
    assert quick.estimated_tets < accurate.estimated_tets


def test_estimated_thickness_refines_a_plate_and_is_recorded():
    r = resolve_recipe(PLATE, MeshRecipe(fidelity="accurate"))
    d = FIDELITY_DEFAULTS["accurate"]
    assert r.size_source == "estimated_thickness"
    assert r.size == pytest.approx(estimate_wall_thickness(PLATE) / d.elements_through_thickness, rel=1e-12)
    assert r.elements_through_thickness == d.elements_through_thickness
    assert any("estimated wall thickness" in n for n in r.notes)


def test_estimated_thickness_is_capped_and_says_so():
    r = resolve_recipe(SHEET, MeshRecipe(fidelity="accurate"))
    d = FIDELITY_DEFAULTS["accurate"]
    assert r.size_source == "estimated_thickness_capped"
    assert r.size == pytest.approx(r.model_diagonal / d.max_bbox_divisions, rel=1e-12)
    assert any("stops at" in n and "wall_thickness" in n for n in r.notes)


def test_a_stated_wall_thickness_is_honoured_without_a_cap():
    r = resolve_recipe(SHEET, MeshRecipe(fidelity="accurate", extra={"wall_thickness": 0.001, "elements_through_thickness": 2}))
    assert r.size == pytest.approx(0.0005, rel=1e-12)
    assert (r.size_source, r.wall_thickness_source, r.elements_through_thickness) == ("wall_thickness", "given", 2)
    # text with units is accepted, and it also tightens an explicit size
    r = resolve_recipe(PLATE, MeshRecipe(size="5 mm", extra={"wall_thickness": "4 mm", "elements_through_thickness": 4}))
    assert r.size == pytest.approx(0.001, rel=1e-12)
    # a thickness that asks for less than the given size changes nothing
    r = resolve_recipe(PLATE, MeshRecipe(size="1 mm", extra={"wall_thickness": "4 mm", "elements_through_thickness": 2}))
    assert (r.size, r.size_source) == (pytest.approx(0.001), "given")


def test_explicit_values_win_over_the_table():
    r = resolve_recipe(CUBE, MeshRecipe(fidelity="quick", size=0.004, min_size=0.001, elements_per_circle=24, threads=3,
                                        curved=False, conformal_interfaces=False))
    assert (r.size, r.size_source, r.min_size, r.elements_per_circle) == (0.004, "given", 0.001, 24)
    assert (r.threads, r.threads_3d, r.threads_high_order) == (3, 1, 3)
    assert (r.curved, r.conformal_interfaces, r.deterministic) == (False, False, True)
    assert r.wall_thickness is None  # a given size switches the thickness estimate off
    assert r.estimated_tets == round(TETS_PER_CUBE * 1e-3 / 0.004**3)
    assert r.estimated_nodes == round(TETS_PER_CUBE * 1e-3 / 0.004**3 * NODES_PER_TET)


def test_deterministic_means_one_thread_for_the_3d_mesher_only():
    assert resolve_recipe(CUBE, MeshRecipe()).threads == DEFAULT_THREADS
    assert resolve_recipe(CUBE, MeshRecipe()).threads_3d == 1
    free = resolve_recipe(CUBE, MeshRecipe(deterministic=False, threads=6))
    assert (free.threads, free.threads_3d) == (6, 6)


def test_custom_needs_a_size_and_estimates_nothing():
    with pytest.raises(InputError, match="custom"):
        resolve_recipe(PLATE, MeshRecipe(fidelity="custom"))
    r = resolve_recipe(PLATE, MeshRecipe(fidelity="custom", size=0.01))
    assert (r.size, r.size_source, r.wall_thickness) == (0.01, "given", None)


def test_refinements_resolve_to_face_ids_and_lower_the_minimum_size():
    recipe = MeshRecipe(size=0.01, refinements=[LocalSize(faces=FacesById(ids=[2, 1, 2]), size="0.5 mm")])
    r = resolve_recipe(CUBE, recipe)
    assert r.refinements[0].face_ids == [1, 2] and r.refinements[0].size == pytest.approx(0.0005)
    assert r.min_size == pytest.approx(0.0005)  # default would be 1 mm; the refinement must not be clamped
    assert any("minimum size lowered" in n for n in r.notes)
    with pytest.raises(InputError, match="does not have"):
        resolve_recipe(CUBE, MeshRecipe(refinements=[LocalSize(faces=FacesById(ids=[99]), size=0.001)]))


def test_refinement_selectors_go_through_the_geometry_engine():
    recipe = MeshRecipe(size=0.01, refinements=[LocalSize(faces=FacesByPlane(normal=(0, 0, 1)), size=0.002)])
    r = resolve_recipe(CUBE, recipe)
    assert r.refinements[0].face_ids == [6]  # the +z face of the hand-written block


def test_extra_options_and_raw_gmsh_overrides():
    extra = {"algorithm_3d": 1, "optimize_netgen": True, "high_order_optimize": 2, "repair_ladder": ["HighOrder"],
             "gmsh_options": {"Mesh.MeshSizeFromCurvatureDeviation": 0.05, "Mesh.Smoothing": 3}, "tetwild_epsilon": 1e-3}
    r = resolve_recipe(CUBE, MeshRecipe(size=0.01, extra=extra))
    assert (r.algorithm_3d, r.optimize_netgen, r.high_order_optimize, r.repair_ladder) == (1, True, 2, ["HighOrder"])
    assert r.ignored_extra == ["tetwild_epsilon"]
    options = r.gmsh_number_options(1e-3)  # lengths leave in the .brep's unit (mm here)
    assert options["Mesh.MeshSizeMax"] == pytest.approx(10.0)
    assert options["Mesh.MeshSizeMin"] == pytest.approx(1.0)
    assert options["Mesh.MeshSizeFromCurvature"] == 16.0
    assert options["Mesh.Algorithm3D"] == 1.0 and options["Mesh.OptimizeNetgen"] == 1.0
    assert options["Mesh.HighOrderOptimize"] == 2.0
    assert options["Mesh.Smoothing"] == 3.0  # the raw override is applied last
    assert options["Mesh.MeshSizeFromCurvatureDeviation"] == 0.05


@pytest.mark.parametrize(
    "recipe",
    [
        {"size": -1.0},
        {"size": 0.001, "min_size": 0.01},
        {"elements_per_circle": 2},
        {"threads": 0},
        {"extra": {"wall_thickness": -0.001}},
        {"extra": {"wall_thickness": 0.002, "elements_through_thickness": 0}},
        {"extra": {"repair_ladder": ["Netgen"]}},
        {"extra": {"gmsh_options": {"Mesh.Smoothing": "three"}}},
        {"extra": {"high_order_optimize": 7}},
        {"refinements": [{"faces": {"by": "id", "ids": [1]}, "size": 0.0}]},
    ],
)
def test_bad_values_are_refused(recipe):
    with pytest.raises(InputError):
        resolve_recipe(CUBE, MeshRecipe(**recipe))


def test_resolved_recipe_is_json_safe_and_complete():
    import json

    r = resolve_recipe(PLATE, MeshRecipe(fidelity="quick"))
    data = json.loads(json.dumps(r.model_dump(mode="json")))
    for key in ("fidelity", "size", "size_source", "min_size", "elements_per_circle", "threads", "threads_3d", "algorithm_2d",
                "algorithm_3d", "optimize", "repair_ladder", "notes", "estimated_tets"):
        assert key in data


def test_the_recipe_field_elements_through_thickness_is_honoured():
    # with a stated thickness: exact, and the field wins over the same key in extra
    r = resolve_recipe(PLATE, MeshRecipe(size=0.01, elements_through_thickness=4,
                                         extra={"wall_thickness": 0.004, "elements_through_thickness": 2}))
    assert (r.size, r.size_source, r.elements_through_thickness) == (pytest.approx(0.001), "wall_thickness", 4)
    # without one: the crude estimate is used even beside a given size, and only as a suggestion
    r = resolve_recipe(PLATE, MeshRecipe(size=0.01, elements_through_thickness=2))
    assert r.wall_thickness_source == "estimated" and r.size_source == "estimated_thickness"
    assert r.size == pytest.approx(estimate_wall_thickness(PLATE) / 2, rel=1e-12)
    # a suggestion never coarsens a given size, and never goes past the table's finest automatic size
    r = resolve_recipe(SHEET, MeshRecipe(fidelity="custom", size=0.002, elements_through_thickness=3))
    assert (r.size, r.size_source) == (0.002, "given")
    assert any("stops at" in n for n in r.notes)
    with pytest.raises(ValueError, match="greater than or equal to 1"):
        MeshRecipe(elements_through_thickness=0)


def test_the_quality_gate_option():
    assert resolve_recipe(CUBE, MeshRecipe()).allow_invalid is False
    assert resolve_recipe(CUBE, MeshRecipe(extra={"allow_invalid": True})).allow_invalid is True
    assert resolve_recipe(CUBE, MeshRecipe()).quality_gate is True
    assert resolve_recipe(CUBE, MeshRecipe(extra={"quality_gate": False})).quality_gate is False
    with pytest.raises(InputError, match="true or false"):
        resolve_recipe(CUBE, MeshRecipe(extra={"quality_gate": "no"}))


BOX_LIKE = block_model(0.1, 0.05, 0.001)  # 1 mm sheet, 100 x 50 mm: thinner than diagonal / 100


def test_a_number_of_elements_that_was_asked_for_is_made_although_the_wall_is_only_estimated():
    """It used to stop at the same size as without the request, so asking for two or three changed nothing."""
    wall = estimate_wall_thickness(BOX_LIKE)
    default = resolve_recipe(BOX_LIKE, MeshRecipe(fidelity="quick"))
    assert default.size_source == "estimated_thickness_capped" and default.size == pytest.approx(default.model_diagonal / 100)
    for asked in ({"elements_through_thickness": 2}, {"extra": {"elements_through_thickness": 2}}):
        r = resolve_recipe(BOX_LIKE, MeshRecipe(fidelity="quick", **asked))
        assert (r.size, r.size_source) == (pytest.approx(wall / 2, rel=1e-12), "estimated_thickness") and not any("stops at" in n for n in r.notes)


def test_a_number_of_elements_that_costs_too_much_goes_as_far_as_the_node_limit_and_says_so():
    wall = estimate_wall_thickness(SHEET)
    r = resolve_recipe(SHEET, MeshRecipe(fidelity="quick", elements_through_thickness=2))
    assert r.size_source == "estimated_thickness_limited" and uniform_nodes(SHEET, r.size) == pytest.approx(ASKED_WALL_NODES, rel=1e-6)
    assert wall / 2 < r.size < r.model_diagonal / 100  # finer than the level goes by itself, coarser than asked
    (note,) = [n for n in r.notes if "stops at" in n]
    assert "2 elements were asked for" in note and "million nodes" in note and f"about {wall / r.size:.2g} through that wall" in note
    # with a measured wall there is no such limit: the owner's number is the owner's number
    given = resolve_recipe(SHEET, MeshRecipe(fidelity="quick", elements_through_thickness=2, extra={"wall_thickness": 0.001}))
    assert given.size == pytest.approx(0.0005)


def test_the_level_defaults_do_not_move():
    """The accuracy runs were made with them: a recipe that asks for no number resolves as before."""
    for model, fidelity, size, source in ((SHEET, "quick", math.sqrt(2.000001) / 100, "estimated_thickness_capped"), (SHEET, "accurate", math.sqrt(2.000001) / 300, "estimated_thickness_capped"),
                                          (BOX_LIKE, "accurate", estimate_wall_thickness(BOX_LIKE) / 3, "estimated_thickness_capped"), (CUBE, "quick", math.sqrt(3) * 0.1 / 25, "bounding_box")):
        r = resolve_recipe(model, MeshRecipe(fidelity=fidelity))
        floor = r.model_diagonal / FIDELITY_DEFAULTS[fidelity].max_bbox_divisions
        assert r.size_source == source and r.size == pytest.approx(max(size, floor) if source != "bounding_box" else size, rel=1e-9)


def test_the_size_for_a_number_of_nodes_is_the_inverse_of_the_estimate():
    for model in (CUBE, PLATE, SHEET):
        for nodes in (1e4, 3e6, 2e7, 6e13):
            assert uniform_nodes(model, size_for_nodes(model, nodes)) == pytest.approx(nodes, rel=1e-9)


def test_every_module_reads_the_numbers_through_a_wall_from_one_table():
    """They were kept in five places. The two rows differ at the quick level, which is the owner's choice to make in one place."""
    from fea.commands import _meshio
    from fea.commands import mesh as command
    from fea.mesh import thickness, walls

    for name in ("quick", "accurate"):
        assert FIDELITY_DEFAULTS[name].elements_through_thickness == walls.RECIPE_ELEMENTS[name]
        assert FIDELITY_DEFAULTS[name].bbox_divisions == walls.RECIPE_DIVISIONS[name]
    assert _meshio.WALL_ELEMENTS is thickness.ELEMENTS_THROUGH_THICKNESS is walls.SUGGESTED_ELEMENTS
    assert thickness.SIZE_CAP_DIAGONAL_DIVISOR is walls.SUGGESTED_DIVISIONS
    assert _meshio.FEWEST_THROUGH_WALL == command.FEW_ELEMENTS == thickness.THIN_WALL_MIN_ELEMENTS == walls.FEWEST_ELEMENTS
    # today's values: another recipe row changes the ids of stored meshes
    assert walls.RECIPE_ELEMENTS == {"quick": 1, "accurate": 3} and walls.SUGGESTED_ELEMENTS == {"quick": 2, "accurate": 3}
    assert walls.RECIPE_DIVISIONS == {"quick": 25.0, "accurate": 60.0} and walls.SUGGESTED_DIVISIONS == {"quick": 20.0, "accurate": 30.0}
