"""A mesh too large to solve is refused, a size in the wrong unit is told, and elements through the walls are honoured or measured and said."""

from __future__ import annotations

import importlib.util
import json
import sys
import time
from pathlib import Path

import pytest
from mesh_shop import chars, go

import fea.commands._meshio as meshio
import fea.commands.mesh  # noqa: F401 - registers the commands
from fea.core.errors import InputError
from fea.core.mesh import Mesh
from fea.core.workspace import Workspace
from fea.engine.registry import get_command


def _parts():
    """The part builders of the geometry tests."""
    name = "geometry_part_builders"
    if name not in sys.modules:
        spec = importlib.util.spec_from_file_location(name, Path(__file__).parents[1] / "geometry" / "test_importer_parts.py")
        sys.modules[name] = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(sys.modules[name])
    return sys.modules[name]


@pytest.fixture(scope="module")
def shop(tmp_path_factory):
    """A block, a strip of 40 x 5 x 0.4 mm, and a block of 20 x 20 x 10 mm with a rib of 0.8 mm on it."""
    from OCP.BRepAlgoAPI import BRepAlgoAPI_Fuse

    parts, folder = _parts(), tmp_path_factory.mktemp("walls")
    ribbed = BRepAlgoAPI_Fuse(parts.box(20.0, 20.0, 10.0), parts.translated(parts.box(0.8, 20.0, 6.0), 9.6, 0.0, 9.0)).Shape()
    ws, ids = Workspace(folder / "ws").ensure(), {}
    for name, shape in (("block", parts.box(60.0, 30.0, 6.0)), ("sheet", parts.box(40.0, 5.0, 0.4)), ("ribbed", ribbed)):
        ids[name] = go(ws, "geometry.import", path=str(parts.write_step(shape, folder / f"{name}.step", product_name=name).resolve())).geometry_id
    return ws, ids


# ------------------------------------------------------------------------------------------ too large to solve
def test_a_mesh_of_one_micrometre_is_refused_before_anything_is_meshed(shop):
    ws, ids = shop
    plan = go(ws, "mesh.plan", geometry_id=ids["block"], fidelity="custom", size="1 um")
    assert plan.may_mesh is False and plan.estimate.nodes > 5e13
    assert plan.verdict.startswith("TOO LARGE: elements of 0.001 mm would make about 6.4e13 nodes; more than 20 million cannot be solved") and "accept_large_mesh=true" in plan.verdict
    began = time.perf_counter()
    with pytest.raises(InputError) as e:
        go(ws, "mesh.generate", geometry_id=ids["block"], fidelity="custom", size="1 um")
    assert time.perf_counter() - began < 5.0
    assert e.value.code == "mesh_too_large" and "20 million" in e.value.message and "accept_large_mesh=true" in e.value.hint and "in metres" in e.value.hint
    assert e.value.details["limit"] == meshio.MAX_NODES == 20_000_000
    # the size it proposes is one that the plan lets through
    size = e.value.hint.split("size='")[1].split("'")[0]
    better = go(ws, "mesh.plan", geometry_id=ids["block"], fidelity="custom", size=size)
    assert better.may_mesh and 4e6 < better.estimate.nodes < 1.1e7


def test_smaller_elements_on_a_face_or_around_a_point_count_too(shop):
    ws, ids = shop
    face = [{"faces": {"by": "id", "ids": [1]}, "size": "2 um"}]
    plan = go(ws, "mesh.plan", geometry_id=ids["block"], fidelity="quick", refinements=face)
    assert not plan.may_mesh and "make those larger" in plan.verdict
    point = [{"point": ["30 mm", "15 mm", "3 mm"], "size": "5 um", "radius": "2 mm"}]
    with pytest.raises(InputError) as e:
        go(ws, "mesh.generate", geometry_id=ids["block"], fidelity="quick", point_sizes=point)
    assert e.value.code == "mesh_too_large" and "make those larger" in e.value.hint


def test_the_limit_gives_way_to_an_explicit_yes_and_to_a_stored_mesh(shop, monkeypatch):
    ws, ids = shop
    args = {"geometry_id": ids["block"], "fidelity": "custom", "size": "5 mm"}
    monkeypatch.setattr(meshio, "MAX_NODES", 100)
    with pytest.raises(InputError, match="cannot be solved"):
        go(ws, "mesh.generate", **args)
    made = go(ws, "mesh.generate", accept_large_mesh=True, **args)
    assert made.counts.nodes > 100
    again = go(ws, "mesh.generate", **args)  # it exists, so nothing can run out of memory
    assert again.reused and again.mesh_id == made.mesh_id
    assert get_command("mesh.generate").input_model.model_fields["accept_large_mesh"].default is False


# ------------------------------------------------------------------------------------------- the wrong unit
def test_a_size_larger_than_the_part_is_told_with_the_unit(shop):
    ws, ids = shop
    plan = go(ws, "mesh.plan", geometry_id=ids["block"], fidelity="custom", size=2)
    (note,) = [n for n in plan.notes if "larger than the whole part" in n]
    assert "2 was read as 2 m; write '2 mm'" in note
    made = go(ws, "mesh.generate", geometry_id=ids["block"], fidelity="custom", size=2)
    assert note in made.warnings and "to read" in made.verdict
    assert note in go(ws, "mesh.info", mesh_id=made.mesh_id).warnings  # and in every later answer
    text = [n for n in go(ws, "mesh.plan", geometry_id=ids["block"], fidelity="custom", size="200 mm").notes if "larger than the whole part" in n]
    assert len(text) == 1 and "was read as" not in text[0] and "'2 mm'" in text[0]
    assert not any("larger than" in n for n in go(ws, "mesh.plan", geometry_id=ids["block"], fidelity="custom", size="6 mm").notes)


# ----------------------------------------------------------------------------------- elements through the walls
def test_two_elements_through_a_thin_sheet_are_made_when_asked_for(shop):
    """The quick level stops at diagonal / 100 = 0.403 mm; asking for two used to change nothing but the note."""
    ws, ids = shop
    plain = go(ws, "mesh.generate", geometry_id=ids["sheet"], fidelity="quick")
    asked = go(ws, "mesh.generate", geometry_id=ids["sheet"], fidelity="quick", elements_through_thickness=2)
    assert plain.settings.size == pytest.approx(0.403e-3, rel=0.01) and plain.through_wall.reached == 1 and plain.through_wall.asked is None
    assert asked.settings.size == pytest.approx(0.1835e-3, rel=0.01) and asked.counts.nodes > 2 * plain.counts.nodes
    assert (asked.through_wall.asked, asked.through_wall.reached) == (2, 2) and "2 elements were asked for" in asked.through_wall.text
    assert asked.through_wall.wall == pytest.approx(0.4e-3, rel=1e-3) and not any("asked for" in n for n in asked.notes)
    assert "an estimate, the average over each body" in plain.through_wall.text and chars(asked) < 6000


def test_a_number_that_is_not_reached_is_said_in_the_plan_and_measured_on_the_mesh(shop):
    ws, ids = shop
    args = {"geometry_id": ids["block"], "fidelity": "custom", "size": "7 mm", "elements_through_thickness": 2, "wall_thickness": "14 mm"}  # a wall of 14 mm that is 6 mm
    made = go(ws, "mesh.generate", **args)
    assert (made.through_wall.asked, made.through_wall.reached) == (2, 1) and made.through_wall.wall == pytest.approx(6e-3, rel=1e-3)
    (note,) = [n for n in made.notes if "asked for" in n]
    assert "2 elements were asked for through the wall and 1 was reached" in note and "wall of 6 mm at face" in note and "size='3 mm'" in note
    # the plan never drops the note: a number that was asked for and is out of reach is told with what it gets
    plan = go(ws, "mesh.plan", geometry_id=ids["sheet"], fidelity="quick", elements_through_thickness=40)
    (told,) = [n for n in plan.notes if "were asked for" in n]
    assert "40 elements were asked for through the wall" in told and "size='0.00917 mm'" in told and plan.may_mesh
    assert plan.settings.size_from.endswith("limited by the number of nodes") and 2.5e6 < plan.estimate.nodes < 3.5e6


def test_a_thin_rib_that_the_average_does_not_see_is_found_on_the_mesh(shop):
    ws, ids = shop
    plan = go(ws, "mesh.plan", geometry_id=ids["ribbed"], fidelity="quick")
    assert any("a thin rib on a thick part is not seen" in n for n in plan.notes) and not any("Measured on mesh_" in n for n in plan.notes)
    made = go(ws, "mesh.generate", geometry_id=ids["ribbed"], fidelity="quick")
    w = made.through_wall
    assert w.reached == 1 and w.wall == pytest.approx(0.8e-3, rel=0.02) and 9.5e-3 < w.position[0] < 10.5e-3
    (note,) = [n for n in made.notes if n.startswith("Only 1 element")]
    assert "wall_thickness='0.8 mm'" in note and "the average over each body" in note
    # what was measured is known to the next plan of the same part
    after = go(ws, "mesh.plan", geometry_id=ids["ribbed"], fidelity="quick")
    assert any(f"Measured on {made.mesh_id}: a wall of 0.8 mm" in n for n in after.notes)


def test_the_walls_can_be_measured_first_and_the_recipe_then_sees_the_rib(shop):
    ws, ids = shop
    args = {"geometry_id": ids["ribbed"], "fidelity": "quick", "elements_through_thickness": 2}
    average, made = go(ws, "mesh.generate", **args), go(ws, "mesh.generate", measure_walls=True, **args)
    assert average.settings.wall_thickness_from == "estimated" and average.settings.wall_thickness > 4e-3
    assert made.settings.wall_thickness == pytest.approx(0.8e-3, rel=1e-3) and made.settings.wall_thickness_from == "given"
    assert made.settings.size == pytest.approx(0.4e-3, rel=1e-3) and made.through_wall.reached >= 2 > average.through_wall.reached
    (note,) = [n for n in made.notes if n.startswith("The walls were measured first")]
    assert "the thinnest is 0.8 mm, behind face" in note and "measured first" not in " ".join(average.notes)
    # the recipe it answers with carries the wall, so a study or another call gets the same mesh without measuring
    assert made.recipe["extra"]["wall_thickness"] == pytest.approx(0.8e-3, rel=1e-3)
    again = go(ws, "mesh.generate", wall_thickness=made.recipe["extra"]["wall_thickness"], **args)
    assert again.reused and again.mesh_id == made.mesh_id


def test_measured_walls_that_ask_for_too_much_or_are_given_twice_are_refused(shop, monkeypatch):
    ws, ids = shop
    with pytest.raises(InputError) as e:
        go(ws, "mesh.generate", geometry_id=ids["ribbed"], measure_walls=True, wall_thickness="1 mm")
    assert "not both" in f"{e.value.message} {e.value.details}"
    monkeypatch.setattr(meshio, "MAX_NODES", 100)
    with pytest.raises(InputError) as e:
        go(ws, "mesh.generate", geometry_id=ids["ribbed"], fidelity="quick", measure_walls=True)
    assert e.value.code == "mesh_too_large" and "thinnest wall that was measured, 0.8 mm behind face" in e.value.hint


def test_the_second_mesher_makes_smaller_elements_around_a_point_too(shop):
    """Every run of fTetWild differs. In 14 meshes the mean edge in the sphere was 0.97 to 1.17 times the size asked for (mean 1.05, standard
    deviation 0.06), so 1.4 holds for each mesh. With the plain size in the sizing field it was 1.10 to 1.51 times in 120 meshes (median
    1.24, 4 of them above 1.4), so the mean of five meshes tells the two apart."""
    ws, ids = shop
    point = [{"point": ["30 mm", "15 mm", "3 mm"], "size": "1 mm", "radius": "3 mm"}]
    args = {"geometry_id": ids["block"], "fidelity": "custom", "size": "5 mm", "mesher": "tetwild", "threads": 4}
    edges = []
    for _ in range(5):
        made = go(ws, "mesh.generate", point_sizes=point, reuse=False, **args)
        (told,) = Mesh.load(ws.mesh_dir(made.mesh_id) / "mesh.h5").meta["point_sizes"]
        assert made.mesher == "ftetwild" and not made.reused and told["reached"] and told["n_edges"] > 100 and told["mean_edge"] < 1.4e-3, told
        assert not any("point size" in n for n in made.notes)
        edges.append(told["mean_edge"])
    assert len(set(edges)) > 1 and sum(edges) / len(edges) < 1.2e-3, edges  # five meshes, not one read five times
    outside = go(ws, "mesh.generate", point_sizes=[{"point": ["30 mm", "15 mm", "3 mm"], "size": "0.4 mm"}], **args)  # one small element
    (told,) = Mesh.load(ws.mesh_dir(outside.mesh_id) / "mesh.h5").meta["point_sizes"]
    assert told["reached"] or any("point size 0" in n for n in outside.notes)  # reached, or said


def test_a_size_given_alone_says_that_no_wall_was_looked_at(shop):
    ws, ids = shop
    args = {"geometry_id": ids["block"], "fidelity": "custom", "size": "7 mm"}
    plan = go(ws, "mesh.plan", **args)
    assert any("The size was given, so no wall is taken into account" in n for n in plan.notes) and any("That is few" in n for n in plan.notes)
    made = go(ws, "mesh.generate", **args)
    assert "The size was given, so the recipe took no wall into account" in made.through_wall.text
    assert any(n.startswith("Only 1 element through a wall of 6 mm") for n in made.notes)


def test_a_mesh_stored_before_walls_were_measured_gets_it_when_it_is_asked_for_again(shop):
    ws, ids = shop
    args = {"geometry_id": ids["block"], "fidelity": "quick"}
    made = go(ws, "mesh.generate", **args)
    path = ws.mesh_dir(made.mesh_id) / "report.json"
    report = json.loads(path.read_text(encoding="utf-8"))
    del report["through_wall"]
    path.write_text(json.dumps(report), encoding="utf-8")
    old = go(ws, "mesh.info", mesh_id=made.mesh_id)
    assert old.through_wall.reached is None and "were not measured" in old.through_wall.text and old.usable == made.usable
    again = go(ws, "mesh.generate", **args)
    assert again.reused and again.through_wall == made.through_wall


def test_a_failed_measurement_does_not_lose_the_mesh(shop, monkeypatch):
    import fea.studies.evidence as evidence

    ws, ids = shop

    def broken(*args, **kwargs):
        raise RuntimeError("no rays today")

    monkeypatch.setattr(evidence, "thickness_evidence", broken)
    made = go(ws, "mesh.generate", geometry_id=ids["block"], fidelity="custom", size="4 mm")
    assert made.usable == "yes" and made.through_wall.reached is None and "no rays today" in made.through_wall.text
