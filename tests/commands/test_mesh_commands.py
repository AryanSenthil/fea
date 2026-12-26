"""Mesh commands on the fixture parts: the plan, the mesh and what is said about it, the records and the wall thickness.

Counts, volumes and places are compared with the stored arrays and with the known sizes of the parts, not with the
answers of other commands. Tolerances are stated inline. The parts are meshed once for the whole module.
"""

from __future__ import annotations

import json
import subprocess
import sys

import numpy as np
import pytest
from mesh_shop import (
    GOOD,
    LOOSE_NAMES,
    MCP_CHARS,
    arrays,
    bring_in,
    bring_in_loosely,
    chars,
    go,
    make_shop,
)

import fea.commands._meshio as meshio
import fea.commands.mesh as mesh_commands
from fea.core.errors import InputError, NotFoundError, SelectionError
from fea.core.study import MeshRecipe
from fea.engine.registry import LocalContext, call, get_command

SHORT = ("mesh.plan", "mesh.list", "mesh.info", "mesh.quality")
JOBS = ("mesh.generate", "mesh.thickness", "mesh.render")
EVERY = (*SHORT, *JOBS, "mesh.delete")


@pytest.fixture(scope="module")
def shop(tmp_path_factory):
    return make_shop(tmp_path_factory.mktemp("mesh"))


# ------------------------------------------------------------------------------------------ registry
def test_registered_with_flags_and_valid_schemas():
    import jsonschema
    for name in EVERY:
        spec = get_command(name)
        assert spec.summary.endswith(".") and len(spec.summary) < 140 and spec.description, name
        assert spec.long_running == (name in JOBS), name
        assert spec.read_only == (name in (*SHORT, "mesh.thickness")), name  # generate and render write files
        assert spec.is_destructive == (name == "mesh.delete"), name
        assert not spec.exclusive, name  # a large mesh does not take the machine for itself unless the owner asks for that
        for model, mode in ((spec.input_model, "validation"), (spec.output_model, "serialization")):
            jsonschema.Draft202012Validator.check_schema(model.model_json_schema(mode=mode))
        for field, prop in spec.input_model.model_json_schema()["properties"].items():
            assert prop.get("description"), f"{name}.{field} has no description"


def test_whether_it_can_be_used_comes_first_in_every_answer_about_a_mesh():
    for name in ("mesh.generate", "mesh.info", "mesh.quality"):
        assert list(get_command(name).output_model.model_fields)[:2] == ["usable", "verdict"], name
    assert list(get_command("mesh.plan").output_model.model_fields)[:2] == ["may_mesh", "verdict"]
    assert next(iter(get_command("mesh.render").output_model.model_fields)) == "usable"


def test_the_arguments_are_those_of_a_study_recipe():
    """Same names, same defaults, and what is given reaches the recipe: a drift between the two would be silent."""
    ours, theirs = mesh_commands.RecipeArgs.model_fields, MeshRecipe.model_fields
    assert set(theirs) <= set(ours)
    for name, field in theirs.items():
        assert ours[name].get_default(call_default_factory=True) == field.get_default(call_default_factory=True), name
    assert mesh_commands.RecipeArgs(geometry_id="geo_x").recipe() == MeshRecipe()
    given = {"fidelity": "quick", "size": 0.002, "min_size": 0.001, "elements_per_circle": 12, "elements_through_thickness": 4, "curved": False,
             "conformal_interfaces": False, "deterministic": False, "threads": 3, "extra": {"repair_ladder": []},
             "envelope": 2e-5}
    recipe = mesh_commands.RecipeArgs(geometry_id="geo_x", wall_thickness="5 mm", refinements=[{"faces": {"by": "id", "ids": [6]}, "size": "0.5 mm"}],
                                      point_sizes=[{"point": ["10 mm", 0, 0.02], "size": "0.2 mm", "radius": "3 mm"}], **given).recipe()
    assert set(given) | {"refinements", "point_sizes"} == set(theirs)  # a new recipe field must be added here too
    for name, value in given.items():
        assert getattr(recipe, name) == (value if name != "extra" else {"repair_ladder": [], "wall_thickness": 0.005}), name
    assert recipe.refinements[0].size == 0.0005 and recipe.refinements[0].faces.ids == [6]
    ball = recipe.point_sizes[0]
    assert [*ball.point, ball.size, ball.radius] == pytest.approx([0.01, 0.0, 0.02, 0.0002, 0.003])


@pytest.mark.parametrize(("args", "word"), [({"fidelity": "custom"}, "size"), ({"elements_per_circle": 2}, "elements_per_circle"), ({"size": 0}, "size"),
                                            ({"size": "2 kg"}, "size"), ({"element_size": 1}, "element_size"),
                                            ({"wall_thickness": 0.01, "extra": {"wall_thickness": 0.02}}, "wall_thickness"),
                                            ({"point_sizes": [{"point": [9, 0, 0], "size": 0.001}]}, "point size"), ({"envelope": "0 mm"}, "envelope")])
def test_wrong_arguments_are_named(shop, args, word):
    with pytest.raises(InputError) as e:
        go(shop.ws, "mesh.plan", geometry_id=shop.ids["l_bracket"], **args)
    assert word in f"{e.value.message} {e.value.details}"


def test_short_commands_load_no_cad_mesh_or_picture_library(shop):
    """In a fresh process: import the module, then run every short command on a stored mesh. h5py is allowed to the two commands
    that say whether the mesh file can still be read, and only to them."""
    heavy = "{'OCP', 'gmsh', 'vtk', 'vtkmodules', 'h5py', 'pyvista', 'pytetwild', 'warp', 'cupy', 'PIL'}"
    code = f"""
import sys
sys.path[:0] = {sys.path!r}
import fea.commands.mesh
from fea.core.workspace import Workspace
from fea.engine.registry import LocalContext, call
def loaded(): return sorted({{m.split('.')[0] for m in sys.modules}} & {heavy})
assert loaded() == [], loaded()
ctx = LocalContext(Workspace({str(shop.ws.root)!r}))
part, mesh = {{"geometry_id": {shop.ids['l_bracket']!r}}}, {{"mesh_id": {shop.meshes['l_bracket']!r}}}
call("mesh.list", {{}}, ctx)
for faces in ({{"by": "cylinder", "radius": "4 mm", "holes_only": True}}, {{"by": "nearest", "point": [0, 0, 0]}}):
    call("mesh.plan", part | {{"refinements": [{{"faces": faces, "size": "1 mm"}}]}}, ctx)
call("mesh.delete", {{"mesh_id": {_copy(shop, 'l_bracket', 'mesh_00000000c0de')!r}}}, ctx)
assert loaded() == [], loaded()
call("mesh.info", mesh, ctx)
call("mesh.quality", mesh, ctx)
assert loaded() == ["h5py"], loaded()
print("light")
"""
    done = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=120)
    assert done.returncode == 0, done.stderr
    assert done.stdout.strip() == "light"


def _copy(shop, part, mesh_id, **changes):
    """The stored mesh of a part once more under another id, its record changed; returns the id."""
    import shutil

    folder = shop.ws.mesh_dir(mesh_id)
    shutil.copytree(shop.ws.mesh_dir(shop.meshes[part]), folder, dirs_exist_ok=True)
    record = json.loads((folder / "mesh.json").read_text(encoding="utf-8"))
    record["id"] = mesh_id
    for key, value in changes.items():
        (record["meta"] if key != "content_hash" else record)[key] = value
    (folder / "mesh.json").write_text(json.dumps(record), encoding="utf-8")
    return mesh_id


# ---------------------------------------------------------------------------------------------- plan
@pytest.mark.parametrize("part", GOOD)
def test_the_plan_is_what_generate_then_does(shop, part):
    before = sorted(p.name for p in (shop.ws.root / "meshes").iterdir())
    plan, made = go(shop.ws, "mesh.plan", geometry_id=shop.ids[part], fidelity="quick"), shop.made[part]
    assert plan.may_mesh and plan.settings == made.settings and plan.choices == made.choices and plan.recipe == made.recipe
    assert plan.stored_mesh == made.mesh_id  # it knows that this mesh is there
    assert 0.5 < plan.estimate.nodes / made.counts.nodes < 1.5  # measured 0.55 to 1.2 on the catalogue parts
    assert plan.estimate.basis and plan.estimate.seconds > 0 and "quick" in " ".join(plan.choices)
    assert go(shop.ws, "mesh.plan", geometry_id=shop.ids[part]).stored_mesh is None  # another recipe, another mesh
    assert sorted(p.name for p in (shop.ws.root / "meshes").iterdir()) == before and chars(plan) < 5000


def test_the_plan_counts_refined_faces_and_says_what_it_cannot_know(shop):
    gid = shop.ids["l_bracket"]
    plain = go(shop.ws, "mesh.plan", geometry_id=gid, fidelity="quick")
    by_hole = go(shop.ws, "mesh.plan", geometry_id=gid, fidelity="quick", refinements=[{"faces": {"by": "cylinder", "radius": "4 mm", "holes_only": True}, "size": "0.4 mm"}])
    assert by_hole.estimate.nodes > 1.3 * plain.estimate.nodes and by_hole.settings.refinements[0].size == pytest.approx(4e-4)
    near = go(shop.ws, "mesh.plan", geometry_id=gid, fidelity="quick", refinements=[{"faces": {"by": "nearest", "point": [0, 0, 0]}, "size": "0.4 mm"}])
    assert near.settings.refinements == [] and any("not in this plan" in n and "0.4 mm" in n for n in near.notes)
    with pytest.raises(SelectionError):
        go(shop.ws, "mesh.plan", geometry_id=gid, refinements=[{"faces": {"by": "cylinder", "radius": "9 mm"}, "size": "1 mm"}])


def test_the_plan_leaves_out_only_the_rules_that_need_the_cad_shape(shop):
    """The plan follows the selection module's own word on what the record can settle; what it settles is what the CAD shape gives."""
    from pydantic import TypeAdapter

    from fea.commands._geometryio import needs_cad_shape, open_geometry, pick_faces
    from fea.core.geometry import FaceSelector

    m = open_geometry(shop.ws, shop.ids["l_bracket"]).model
    for given, needs in (({"by": "extreme", "direction": [0, 0, 1]}, False), ({"by": "plane", "normal": [0, 0, -1]}, False), ({"by": "nearest", "point": [0.06, 0, 0.0025]}, True)):
        rule = TypeAdapter(FaceSelector).validate_python(given)
        plan = go(shop.ws, "mesh.plan", geometry_id=m.id, fidelity="quick", refinements=[{"faces": given, "size": "1 mm"}])
        assert needs_cad_shape(m, rule) == needs == any("not in this plan" in n for n in plan.notes), given
        assert [r.faces for r in plan.settings.refinements] == ([] if needs else [mesh_commands.ranges(pick_faces(m, rule, load_cad=True))])


def test_the_plan_says_when_the_wall_gets_fewer_elements_than_the_thickness_module_suggests(shop):
    from fea.mesh.thickness import ELEMENTS_THROUGH_THICKNESS

    assert mesh_commands.WALL_ELEMENTS == ELEMENTS_THROUGH_THICKNESS  # repeated there, because that module loads NumPy and Warp

    def notes(**args):
        return [n for n in go(shop.ws, "mesh.plan", geometry_id=shop.ids["two_plate_assembly"], **args).notes if "through the" in n]

    (note,) = notes(fidelity="quick")
    # two plates of 100 x 50 x 5 mm: 2 x volume / surface = 4.35 mm, and the quick recipe puts one element through that
    assert "about 1 element through the estimated wall of 4.35 mm" in note and "suggests 2" in note and "size='2.17 mm'" in note and "A suggestion" in note
    (given,) = notes(fidelity="quick", wall_thickness="5 mm")
    assert "about 1 element through the wall of 5 mm" in given and "size='2.5 mm'" in given
    assert notes(fidelity="quick", wall_thickness="5 mm", size="2.5 mm") == []  # following it settles it
    assert notes() == []  # accurate has 3
    # a number or a size of the caller's own is used, and what it means for the wall is said all the same
    assert notes(fidelity="quick", elements_through_thickness=1) == [note]
    (own_size,) = notes(fidelity="custom", size="5 mm")
    assert "That is few" in own_size and "size='2.17 mm'" in own_size


def test_the_plan_of_a_failed_part_says_that_it_would_be_refused(shop):
    plan = go(shop.ws, "mesh.plan", geometry_id=shop.ids["open_shell"])
    assert plan.may_mesh is False and "FAILED" in plan.verdict and "unless the owner accepts" in plan.verdict


# ------------------------------------------------------------------------------------------ generate
@pytest.mark.parametrize(("part", "volume", "bodies", "faces"), [
    ("l_bracket", None, 1, 11), ("two_plate_assembly", 2 * 0.1 * 0.05 * 0.005, 2, 12), ("stepped_shaft", None, 1, None)])
def test_the_answer_agrees_with_the_stored_arrays_and_the_cad_part(shop, part, volume, bodies, faces):
    from fea.core.mesh import boundary_tris

    out, m = shop.made[part], arrays(shop, part)
    assert out.usable == "yes" and out.verdict.startswith("USABLE") and out.ask_owner == [] and not out.reused
    assert (out.counts.nodes, out.counts.elements, out.counts.degrees_of_freedom) == (m.n_nodes, m.n_tets, 3 * m.n_nodes)
    skin = boundary_tris(m.tets)[0]  # triangles that belong to one element only: the real outer surface
    assert out.counts.outer_triangles == len(skin)
    assert out.counts.outer_triangles + 2 * out.counts.interface_triangles == m.n_tris  # the arrays hold those between bodies once per side
    assert out.counts.bodies == bodies and faces in (None, out.counts.faces)
    assert out.quality.certified and out.quality.invalid_elements == 0 and out.quality.worst_scaled_jacobian > 0
    assert out.cad_agreement.volume_relative_error < 1e-3 and out.cad_agreement.largest_face_area_relative_error < 5e-3  # 8 elements per circle
    if volume:
        assert out.cad_agreement.cad_volume == pytest.approx(volume, rel=1e-6) and out.cad_agreement.volume == pytest.approx(volume, rel=1e-6)
    assert out.mesher == "gmsh" and "standard mesher" in out.why_this_mesher and out.seconds > 0 and chars(out) < 6000


def test_joined_bodies_are_counted_apart_from_the_outer_surface(shop):
    """The plates overlap on 40 x 50 mm: face 6 of the lower plate against face 11 of the upper one."""
    out, m = shop.made["two_plate_assembly"], arrays(shop, "two_plate_assembly")
    joined = out.interfaces.joined
    assert out.interfaces.count == len(joined) == 1 and joined[0].area == pytest.approx(0.04 * 0.05, rel=1e-6)
    assert {joined[0].bodies[0], joined[0].bodies[1]} == {1, 2} and out.interfaces.separate_groups == [[1, 2]]
    centre = m.nodes[m.tris[:, :3]].mean(axis=1)
    # the overlap in x is where both plates are; the interface lies in the plane between them
    lower, upper = (m.nodes[np.unique(m.tets[m.tet_body == b][:, :4])] for b in (1, 2))
    x0, x1 = upper[:, 0].min(), lower[:, 0].max()
    between = np.isclose(centre[:, 2], 0.005, atol=1e-9) & (centre[:, 0] > x0) & (centre[:, 0] < x1)
    assert x1 - x0 == pytest.approx(0.04, abs=1e-9) and int(between.sum()) == 2 * out.counts.interface_triangles
    loose = go(shop.ws, "mesh.generate", geometry_id=shop.ids["two_plate_assembly"], fidelity="quick", conformal_interfaces=False)
    assert loose.interfaces.separate_groups == [[1], [2]] and loose.counts.interface_triangles == 0 and loose.mesh_id != out.mesh_id
    assert any("not all connected" in w for w in loose.warnings)


def test_the_same_arguments_return_the_stored_mesh(shop):
    again = go(shop.ws, "mesh.generate", geometry_id=shop.ids["l_bracket"], fidelity="quick")
    assert again.reused and again.mesh_id == shop.meshes["l_bracket"] and again.seconds == shop.made["l_bracket"].seconds
    fresh = go(shop.ws, "mesh.generate", geometry_id=shop.ids["l_bracket"], fidelity="quick", reuse=False)
    assert not fresh.reused and fresh.mesh_id == again.mesh_id and fresh.counts == again.counts  # deterministic


def test_a_stored_mesh_judged_with_other_limits_says_so(shop, monkeypatch):
    """A quality limit changed in the code: the stored verdict still goes by the old one, and every answer about the mesh names both."""
    from fea.mesh.quality import QualityThresholds

    ask = {"mesh_id": shop.meshes["l_bracket"]}
    assert go(shop.ws, "mesh.info", **ask).notes == []
    monkeypatch.setattr(meshio, "QualityThresholds", lambda: QualityThresholds(poor_scaled_jacobian=0.3))
    again = go(shop.ws, "mesh.generate", geometry_id=shop.ids["l_bracket"], fidelity="quick")
    assert again.reused
    for answer in (again, go(shop.ws, "mesh.info", **ask), go(shop.ws, "mesh.quality", **ask)):
        (note,) = answer.notes
        assert "(poor_scaled_jacobian: 0.2 then, 0.3 now)" in note and "reuse=false" in note and answer.usable == "yes"


def test_a_stored_mesh_compared_with_cad_by_other_limits_says_so(shop, monkeypatch):
    """The two limits of that comparison are in the record. A looser and a stricter one are told; a record from before says nothing."""
    from fea.mesh import generate

    ask, record = {"mesh_id": shop.meshes["l_bracket"]}, shop.ws.mesh_dir(shop.meshes["l_bracket"]) / "mesh.json"
    kept = json.loads(record.read_text(encoding="utf-8"))["meta"]["cad_agreement"]["limits"]
    assert kept == {"volume_warn_rel": generate.VOLUME_WARN_REL, "area_warn_rel": generate.AREA_WARN_REL} == {"volume_warn_rel": 1e-3, "area_warn_rel": 1e-2}
    assert go(shop.ws, "mesh.info", **ask).notes == []
    for name, key, value in (("VOLUME_WARN_REL", "volume_warn_rel", 5e-3), ("AREA_WARN_REL", "area_warn_rel", 2e-3)):
        with monkeypatch.context() as patch:
            patch.setattr(generate, name, value)
            for command in ("mesh.info", "mesh.quality"):
                answer = go(shop.ws, command, **ask)
                (note,) = answer.notes
                assert f"({key}: {kept[key]} then, {value} now)" in note and "reuse=false" in note and "CAD part" in note
            plain = record.read_text(encoding="utf-8")
            older = json.loads(plain)
            del older["meta"]["cad_agreement"]["limits"]
            try:
                record.write_text(json.dumps(older), encoding="utf-8")
                assert go(shop.ws, "mesh.info", **ask).notes == []
            finally:
                record.write_text(plain, encoding="utf-8")
    assert go(shop.ws, "mesh.info", **ask).notes == []


def test_a_mesh_of_the_other_mesher_keeps_the_same_two_limits(shop):
    """What the record of an fTetWild mesh is made with, on a stored mesh: that mesher itself need not run for it."""
    from fea.commands._geometryio import open_geometry
    from fea.commands._meshmake import _compare_with_cad
    from fea.core.mesh import Mesh
    from fea.mesh.generate import agreement_limits

    mesh = Mesh.load(shop.ws.mesh_dir(shop.meshes["l_bracket"]) / "mesh.h5")
    made, _ = _compare_with_cad(mesh, open_geometry(shop.ws, shop.ids["l_bracket"]).model, volume_told=False)
    assert made["limits"] == agreement_limits() and made["volume_rel_error"] < 1e-3


def test_refinements_make_smaller_elements_where_they_were_asked_for(shop):
    gid, holes = shop.ids["l_bracket"], {"by": "cylinder", "radius": "4 mm", "holes_only": True}
    faces = [f.id for f in go(shop.ws, "geometry.faces", geometry_id=gid, select=holes).faces]
    # 'nearest' needs the CAD shape, which a job may load: (0.06, 0, 0.0025) lies on the front face of the base
    out = go(shop.ws, "mesh.generate", geometry_id=gid, fidelity="quick", refinements=[{"faces": holes, "size": "1 mm"}, {"faces": {"by": "nearest", "point": [0.06, 0, 0.0025]}, "size": "1.5 mm"}])
    assert len(out.settings.refinements) == 2 and out.counts.nodes > 1.3 * shop.made["l_bracket"].counts.nodes and out.usable == "yes"
    from fea.core.mesh import Mesh

    fine, coarse = Mesh.load(shop.ws.mesh_dir(out.mesh_id) / "mesh.h5"), arrays(shop, "l_bracket")

    def edge(m):  # mean edge length on the holes
        x = m.nodes[m.tris[np.isin(m.tri_face, faces)][:, :3]]
        return float(np.linalg.norm(x - np.roll(x, 1, axis=1), axis=2).mean())

    assert edge(fine) < 1.3e-3 < edge(coarse)


def test_a_failed_part_is_refused_and_meshed_only_when_the_owner_accepts(shop):
    from fea.core.errors import GateFailure

    gid, before = shop.ids["two_bodies_unexpected"], len(list((shop.ws.root / "meshes").iterdir()))
    for extra in ({}, {"mesher": "auto"}, {"mesher": "tetwild"}):
        with pytest.raises(GateFailure) as e:
            go(shop.ws, "mesh.generate", geometry_id=gid, fidelity="quick", **extra)
        assert "body_count_mismatch" in e.value.message and "owner_accepts_failed_geometry=true" in e.value.hint
    assert len(list((shop.ws.root / "meshes").iterdir())) == before
    out = go(shop.ws, "mesh.generate", geometry_id=gid, fidelity="quick", owner_accepts_failed_geometry=True)
    assert out.usable == "ask_owner" and out.verdict.startswith("ASK THE OWNER FIRST") and "body_count_mismatch" in out.ask_owner[0]
    for name in ("mesh.info", "mesh.quality"):  # every later answer about it says so too
        assert go(shop.ws, name, mesh_id=out.mesh_id).usable == "ask_owner", name
    assert next(e for e in go(shop.ws, "mesh.list").meshes if e.mesh_id == out.mesh_id).usable == "ask_owner"
    with pytest.raises(GateFailure):  # the acceptance was for that one call
        go(shop.ws, "mesh.generate", geometry_id=gid, fidelity="quick")


def test_no_flag_other_than_the_named_one_lets_a_failed_part_through():
    text = json.dumps({n: get_command(n).input_model.model_json_schema() for n in EVERY if n != "mesh.generate"})
    assert "owner_accepts" not in text
    doc = get_command("mesh.generate").input_model.model_json_schema()["properties"]["owner_accepts_failed_geometry"]["description"]
    assert "Never set it on your own judgement" in doc


# ---------------------------------------------------- a geometry check passed only against looser limits
def test_a_pass_against_looser_limits_is_told_with_every_mesh_answer(tmp_path, workspace):
    """'usable' stays "yes", because the owner approved the limits at the import, but no answer gives it without saying so."""
    gid, names = bring_in_loosely(workspace, tmp_path), ", ".join(LOOSE_NAMES)
    plan = go(workspace, "mesh.plan", geometry_id=gid, fidelity="quick")
    assert plan.may_mesh and any(names in n and "looser than the default" in n for n in plan.notes)
    out = go(workspace, "mesh.generate", geometry_id=gid, fidelity="quick")
    answers = [out, go(workspace, "mesh.info", mesh_id=out.mesh_id), go(workspace, "mesh.quality", mesh_id=out.mesh_id)]
    (workspace.mesh_dir(out.mesh_id) / meshio.REPORT_NAME).unlink()  # as for a mesh made by a script: told from the geometry's record
    answers += [go(workspace, "mesh.info", mesh_id=out.mesh_id), go(workspace, "mesh.quality", mesh_id=out.mesh_id)]
    for a in answers:
        assert a.usable == "yes" and a.verdict.startswith("USABLE, but this part passed the geometry check only against limits looser than the default")
        assert names in a.verdict and "Tell the owner." in a.verdict and len(a.notes) == 1 and names in a.notes[0]
    (row,) = go(workspace, "mesh.list").meshes
    assert row.usable == "yes" and row.looser_limits == LOOSE_NAMES
    assert any(names in n for n in go(workspace, "mesh.thickness", geometry_id=gid).notes)


def test_the_default_and_stricter_limits_add_nothing(shop, tmp_path, workspace):
    from fea.geometry.fixtures import build

    path = str(build("l_bracket", tmp_path).step_path)
    gid = go(workspace, "geometry.import", path=path, limits={"max_size": "10 m", "tolerance_fail_rel": 1e-4}).geometry_id
    strict = go(workspace, "mesh.generate", geometry_id=gid, fidelity="quick")
    for a in (strict, *shop.made.values()):
        assert a.usable == "yes" and a.verdict.startswith("USABLE: ") and a.notes == []
    assert all(e.looser_limits == [] for e in (*go(workspace, "mesh.list").meshes, *go(shop.ws, "mesh.list").meshes))


# ------------------------------------------------------------------------- when the geometry is deleted
def test_deleting_the_geometry_finds_the_mesh_and_what_was_known_stays_known(tmp_path, workspace):
    gid = bring_in_loosely(workspace, tmp_path)
    mesh_id = go(workspace, "mesh.generate", geometry_id=gid, fidelity="quick").mesh_id
    with pytest.raises(InputError) as e:
        go(workspace, "geometry.delete", geometry_id=gid)
    assert e.value.code == "geometry_in_use" and e.value.details["dependents"] == [f"mesh {mesh_id}"]
    before = go(workspace, "mesh.info", mesh_id=mesh_id)
    assert go(workspace, "geometry.delete", geometry_id=gid, dependents="keep").orphaned == [f"mesh {mesh_id}"]
    for name in ("mesh.info", "mesh.quality"):
        after = go(workspace, name, mesh_id=mesh_id)
        assert (after.usable, after.verdict) == (before.usable, before.verdict) and after.notes[:1] == before.notes
        assert len(after.notes) == 2 and "no longer stored" in after.notes[1]
    assert go(workspace, "mesh.list").meshes[0].looser_limits == LOOSE_NAMES
    assert bring_in_loosely(workspace, tmp_path) == gid and go(workspace, "mesh.info", mesh_id=mesh_id).notes == before.notes  # as the note says
    assert go(workspace, "geometry.delete", geometry_id=gid, dependents="delete").deleted_dependents == [f"mesh {mesh_id}"]
    assert go(workspace, "mesh.list").total == 0


# ------------------------------------------------------------------------------------- list and info
def test_list_pages_filters_and_survives_a_broken_folder(shop):
    broken, unfinished = shop.ws.mesh_dir("mesh_0000000bad00"), shop.ws.mesh_dir("mesh_0000000bad02")
    for folder in (broken, unfinished):
        folder.mkdir(parents=True)
        (folder / "mesh.json").write_text("{not json", encoding="utf-8")
    (broken / "mesh.h5").write_bytes(b"")  # without its arrays a mesh is still being written, and is not listed at all
    try:
        everything = go(shop.ws, "mesh.list")
        assert everything.total >= 3 and {e.mesh_id for e in everything.meshes} >= set(shop.meshes.values())
        assert len(everything.notes) == 1 and everything.notes[0].startswith("mesh_0000000bad00 is left out")
        assert [e.created for e in everything.meshes] == sorted((e.created for e in everything.meshes), reverse=True)
        walked, offset = [], 0
        while offset is not None:
            page = go(shop.ws, "mesh.list", limit=2, offset=offset)
            walked, offset = walked + [e.mesh_id for e in page.meshes], page.next_offset
        assert walked == [e.mesh_id for e in everything.meshes]
        mine = go(shop.ws, "mesh.list", geometry_id=shop.ids["stepped_shaft"])
        assert mine.total >= 1 and {e.geometry_id for e in mine.meshes} == {shop.ids["stepped_shaft"]}
        with pytest.raises(NotFoundError):
            go(shop.ws, "mesh.info", mesh_id="mesh_0000000bad01")
        with pytest.raises(Exception) as e:
            go(shop.ws, "mesh.info", mesh_id="mesh_0000000bad00")
        assert e.value.code == "damaged_mesh"
    finally:
        for folder in (broken, unfinished):
            mesh_commands.remove_folder(folder)


def test_an_empty_workspace_is_a_normal_answer(workspace):
    out = go(workspace, "mesh.list")
    assert out.total == 0 and out.meshes == [] and out.next_offset is None


@pytest.mark.parametrize("bad", ["../../geometry", "mesh_..", "geo_123456789abc", "", "C:\\Windows", "mesh_1/../../x"])
def test_an_id_cannot_leave_the_mesh_folder(shop, bad):
    for name in ("mesh.info", "mesh.delete", "mesh.quality"):
        with pytest.raises((InputError, NotFoundError)):
            go(shop.ws, name, mesh_id=bad)


def test_info_repeats_the_answer_of_generate(shop):
    for part in GOOD:
        info, made = go(shop.ws, "mesh.info", mesh_id=shop.meshes[part]).model_dump(), shop.made[part].model_dump()
        shared = set(info) & set(made) - {"seconds"}  # another test makes one of the meshes again
        assert {"verdict", "counts", "quality", "cad_agreement", "interfaces", "warnings", "settings", "recipe"} <= shared
        assert {k: info[k] for k in shared} == {k: made[k] for k in shared}


def test_a_mesh_whose_certificate_failed_or_is_missing_is_not_called_usable(shop):
    record = json.loads((shop.ws.mesh_dir(shop.meshes["l_bracket"]) / "mesh.json").read_text(encoding="utf-8"))["meta"]
    bad = record["quality"] | {"n_invalid": 2, "n_inverted": 1, "n_uncertain": 1}
    for k, (quality, word) in enumerate(((bad, "NOT USABLE"), (None, "ASK THE OWNER"))):
        mesh_id = _copy(shop, "l_bracket", f"mesh_00000000ab0{k}", quality=quality)
        try:
            info = go(shop.ws, "mesh.info", mesh_id=mesh_id)
            assert info.verdict.startswith(word) and info.usable != "yes" and info.quality.certified == (quality is not None)
            assert go(shop.ws, "mesh.quality", mesh_id=mesh_id).usable == info.usable
        finally:
            go(shop.ws, "mesh.delete", mesh_id=mesh_id)


def test_a_mesh_made_outside_the_commands_is_described_as_far_as_it_is_known(shop):
    """A mesh stored by ``generate_mesh`` alone has no report beside it: nothing fails, and what is unknown is said."""
    mesh_id = _copy(shop, "two_plate_assembly", "mesh_0000000000fe")
    (shop.ws.mesh_dir(mesh_id) / meshio.REPORT_NAME).unlink()
    try:
        info, made = go(shop.ws, "mesh.info", mesh_id=mesh_id), shop.made["two_plate_assembly"]
        assert info.counts.nodes == made.counts.nodes and info.quality == made.quality
        out = go(shop.ws, "mesh.quality", mesh_id=mesh_id)
        assert out.worst_elements and all(w.nearest_face is None for w in out.worst_elements)
    finally:
        go(shop.ws, "mesh.delete", mesh_id=mesh_id)


# ------------------------------------------------------------------------------------------- quality
@pytest.mark.parametrize("part", GOOD)
def test_quality_report_against_the_arrays(shop, part):
    from fea.mesh.quality import element_measures

    out, m = go(shop.ws, "mesh.quality", mesh_id=shop.meshes[part], worst=8), arrays(shop, part)
    values = element_measures(m)
    assert out.certified and out.elements == m.n_tets and out.invalid_elements == 0 and chars(out) < MCP_CHARS
    for row in out.measures:
        if row.name in values:
            assert sum(b.count for b in row.histogram) == m.n_tets, row.name  # values outside the intervals are not lost
            v = values[row.name]
            if row.worse and row.worst is not None:
                assert row.worst == pytest.approx(v.min() if row.worse == "low" else v.max(), rel=2e-3), row.name
    assert out.poor_elements == int((values["scaled_jacobian_curved"] < 0.2).sum()) and len(out.worst_elements) == 8
    assert {w.element for w in out.worst_elements[:3]} <= set(np.argsort(values["scaled_jacobian_curved"])[:20].tolist())
    for w in out.worst_elements:
        assert w.position == pytest.approx(m.nodes[m.tets[w.element, :4]].mean(axis=0).tolist(), abs=1e-6)
        x = m.nodes[m.tris[m.tri_face == w.nearest_face][:, :3]].mean(axis=1)
        gap = float(np.linalg.norm(x - np.asarray(w.position), axis=1).min())
        assert w.distance_to_face <= gap + 1e-9  # no farther than the nearest triangle centre of that face


def test_quality_advice_counts_only_poor_elements(shop):
    out = go(shop.ws, "mesh.quality", mesh_id=shop.meshes["two_plate_assembly"])
    assert out.poor_elements == 0 and out.advice == ["No element is poor, so nothing needs to be refined for quality."]
    out = go(shop.ws, "mesh.quality", mesh_id=shop.meshes["l_bracket"], worst=0)
    assert out.worst_elements == [] and out.poor_elements and all("poor" in a for a in out.advice) and out.advice


# -------------------------------------------------------------------------------------------- delete
def test_delete_removes_one_mesh_and_nothing_else(shop):
    mesh_id = _copy(shop, "l_bracket", "mesh_0000000000de")
    others = {p.name for p in (shop.ws.root / "meshes").iterdir()} - {mesh_id}
    size = sum(p.stat().st_size for p in shop.ws.mesh_dir(mesh_id).rglob("*") if p.is_file())
    out = go(shop.ws, "mesh.delete", mesh_id=mesh_id)
    assert out.deleted and out.freed_bytes == size and {p.name for p in (shop.ws.root / "meshes").iterdir()} == others
    with pytest.raises(NotFoundError) as e:
        go(shop.ws, "mesh.delete", mesh_id=mesh_id)
    assert e.value.code == "unknown_mesh" and shop.meshes["l_bracket"] in e.value.hint


# ----------------------------------------------------------------------------------------- thickness
@pytest.mark.parametrize(("part", "wall"), [("two_plate_assembly", 0.005), ("l_bracket", 0.005)])
def test_wall_thickness_is_measured_and_only_suggests(shop, part, wall):
    before = sorted(p.name for p in shop.ws.root.rglob("*"))
    out = go(shop.ws, "mesh.thickness", geometry_id=shop.ids[part])
    assert out.thinnest.thickness == pytest.approx(wall, rel=1e-3) and out.n_missing <= 0.01 * out.n_points
    a, b = np.asarray(out.thinnest.position), np.asarray(out.thinnest.opposite)
    assert np.linalg.norm(a - b) == pytest.approx(wall, rel=1e-3)
    assert out.spread.percent_1 <= out.spread.median <= out.spread.largest and out.spread.percent_1 == pytest.approx(wall, rel=1e-3)
    assert "Suggestion" in out.verdict and out.verdict.endswith("The owner decides.")
    # two things that are easy to take for one: the size the walls were compared with, and the size that is suggested
    assert "(the size an accurate mesh of this part gets when none is given; 'size' compares with another)" in out.verdict
    assert "It follows from the wall alone, not from the size compared with." in out.verdict
    assert sorted(p.name for p in shop.ws.root.rglob("*")) == before and chars(out) < MCP_CHARS
    for s in out.suggestions:
        assert s.size <= wall / s.elements_through_thickness * (1 + 1e-3)
        plan = go(shop.ws, "mesh.plan", geometry_id=shop.ids[part], **s.arguments)  # the suggestion can be used as it is
        assert plan.settings.size == pytest.approx(s.size, rel=1e-3)


def test_nothing_enforces_the_suggested_thickness(shop):
    """Elements far larger than the wall are meshed without a complaint about the number through the wall."""
    out = go(shop.ws, "mesh.generate", geometry_id=shop.ids["two_plate_assembly"], fidelity="custom", size="20 mm", elements_through_thickness=1)
    assert out.usable == "yes" and out.ask_owner == []


def test_thickness_compares_with_a_given_size(shop):
    few = go(shop.ws, "mesh.thickness", geometry_id=shop.ids["two_plate_assembly"], size="10 mm")
    many = go(shop.ws, "mesh.thickness", geometry_id=shop.ids["two_plate_assembly"], size="1 mm")
    assert few.compared_size == 0.01 and few.n_thin_walls > 0 and few.thin_walls[0].elements_through == pytest.approx(0.5, rel=1e-3)
    assert many.n_thin_walls == 0 and "every wall" in many.verdict
    assert "Compared with elements of 10 mm (the size that was given)" in few.verdict and "Compared with elements of 1 mm (the size that was given)" in many.verdict
    assert [s.size for s in few.suggestions] == [s.size for s in many.suggestions]  # the suggestion does not depend on it


def test_thickness_of_a_failed_part_says_so(shop):
    out = go(shop.ws, "mesh.thickness", geometry_id=shop.ids["open_shell"])
    assert any("failed the geometry check" in n for n in out.notes) and any("not closed" in n for n in out.notes)


# ------------------------------------------------------------------------------------- large meshes
@pytest.mark.slow
@pytest.mark.parametrize("part", ["thin_wall_box", "heat_sink"])
def test_answers_stay_small_for_a_large_mesh(tmp_path, workspace, part):
    ids = bring_in(workspace, tmp_path, [part])
    out = go(workspace, "mesh.generate", geometry_id=ids[part])
    assert out.usable == "yes" and out.counts.nodes > 700_000
    sizes = {"mesh.generate": chars(out)} | {n: chars(go(workspace, n, mesh_id=out.mesh_id)) for n in ("mesh.info", "mesh.quality")}
    sizes |= {n: chars(go(workspace, n, geometry_id=ids[part])) for n in ("mesh.plan", "mesh.thickness")}
    print(part, out.counts.nodes, out.seconds, sizes)
    assert max(sizes.values()) < MCP_CHARS / 1.5, sizes


def test_the_longest_list_page_stays_below_the_limit(shop):
    from fea.commands.geometry import LIST_MAX

    made = [_copy(shop, "l_bracket", f"mesh_1111{k:08x}") for k in range(60)]
    try:
        page = go(shop.ws, "mesh.list", limit=LIST_MAX)
        assert chars(page) < MCP_CHARS and page.total >= 60 and (page.next_offset is None) == (len(page.meshes) == page.total)
    finally:
        for mesh_id in made:
            call("mesh.delete", {"mesh_id": mesh_id}, LocalContext(shop.ws))
