"""Small things of the geometry and mesh commands: a name on a repeated import, limits that nothing can pass, a sew tolerance
as large as the part, a smallest element size above the size, a Gmsh option that does not exist, how fTetWild is called when
it was asked for, and the options of this call on a mesh from the store."""

from __future__ import annotations

from pathlib import Path

import pytest
from mesh_shop import go
from test_study_parts import own_copy, study_shop

from fea.commands._meshio import open_mesh, summary
from fea.core.errors import InputError, MeshError
from fea.core.workspace import Workspace
from fea.engine.registry import load_commands, validate_args


@pytest.fixture(scope="module")
def bar_file(tmp_path_factory) -> str:
    from fea.geometry.fixtures import build

    return str(Path(build("cantilever_bar", tmp_path_factory.mktemp("small_parts")).step_path).resolve())


@pytest.fixture(scope="module")
def shop(tmp_path_factory):
    return own_copy(study_shop(tmp_path_factory), tmp_path_factory.mktemp("small_refusals"))


# ----------------------------------------------------------------------------------- geometry.import
def test_a_repeated_import_keeps_the_stored_name_unless_asked_to_rename(bar_file, tmp_path):
    """geometry_import {path, name} on a file already stored renamed the part, and every later answer about it and its meshes
    carried the new name, without a word."""
    ws = Workspace(tmp_path / "ws").ensure()
    first = go(ws, "geometry.import", path=bar_file, name="bar rev A")
    assert first.name == "bar rev A" and not first.reused and not any("rev A" in note for note in first.notes)
    again = go(ws, "geometry.import", path=bar_file, name="bar rev B")
    assert again.geometry_id == first.geometry_id and again.reused and again.name == "bar rev A"
    assert again.notes[0].startswith("this file was imported before and is stored as 'bar rev A': the name 'bar rev B' given now was not used.")
    assert "rename=true" in again.notes[0] and go(ws, "geometry.info", geometry_id=first.geometry_id).name == "bar rev A"
    plain = go(ws, "geometry.import", path=bar_file)  # no name: nothing to say
    assert plain.name == "bar rev A" and plain.reused and not any("rev" in note for note in plain.notes)
    asked = go(ws, "geometry.import", path=bar_file, name="bar rev B", rename=True)
    assert asked.geometry_id == first.geometry_id and asked.reused and asked.name == "bar rev B"
    assert asked.notes[0].startswith("the stored part was renamed from 'bar rev A' to 'bar rev B'")
    same = go(ws, "geometry.import", path=bar_file, name="bar rev B")
    assert same.name == "bar rev B" and not any("rev" in note for note in same.notes)
    with pytest.raises(InputError) as refused:
        go(ws, "geometry.import", path=bar_file, rename=True)
    assert "'rename' needs the new 'name'" in refused.value.message
    assert go(ws, "geometry.list").total == 1


def test_limits_that_no_model_can_pass_are_refused(bar_file):
    """--limits {'min_size': '1 m', 'max_size': '1 mm'} was accepted and ended as FAILED scale_suspect, which blames the file."""
    spec = load_commands()["geometry.import"]
    for limits, said in (({"min_size": "1 m", "max_size": "1 mm"}, "min_size 1 m is above max_size 0.001 m"),
                         ({"max_size": "0.5 mm"}, "min_size 0.001 m (the default) is above max_size 0.0005 m"),
                         ({"min_size": "60 m"}, "min_size 60 m is above max_size 50 m (the default)")):
        with pytest.raises(InputError) as refused:
            validate_args(spec, {"path": bar_file, "limits": limits, "owner_approved_limits": True})
        assert said in refused.value.message and "no model can pass these limits" in refused.value.message
    for limits in ({"min_size": "2 mm", "max_size": "2 mm"}, {"min_size": "0.1 mm"}, {"max_size": "80 m"}, {}):
        assert validate_args(spec, {"path": bar_file, "limits": limits, "owner_approved_limits": True}).limits is not None


def test_a_sew_tolerance_as_large_as_the_part_is_refused_and_nothing_is_kept(bar_file, tmp_path):
    """--sew --sew-tolerance '1 m' on a 200 mm part was accepted, and the answer had sew: null."""
    ws = Workspace(tmp_path / "ws").ensure()
    with pytest.raises(InputError) as refused:
        go(ws, "geometry.import", path=bar_file, sew=True, sew_tolerance="1 m")
    assert refused.value.code == "sew_tolerance_too_large" and "sew_tolerance 1 m is not smaller than the part" in refused.value.message
    assert "100 x 10 x 10 mm" in refused.value.message and "nothing was kept" in refused.value.hint
    assert go(ws, "geometry.list").total == 0  # what this import stored is gone again
    kept = go(ws, "geometry.import", path=bar_file, sew=True, sew_tolerance="0.02 mm")
    assert kept.may_simulate and go(ws, "geometry.list").total == 1


# ------------------------------------------------------------------------------------- mesh.generate
@pytest.mark.parametrize("command", ["mesh.plan", "mesh.generate"])
def test_a_smallest_size_above_the_size_says_what_to_give(shop, command):
    with pytest.raises(InputError) as refused:
        go(shop.ws, command, geometry_id=shop.bar, size="2 mm", min_size="5 mm")
    assert "min_size 0.005 m is larger than the target size 0.002 m" in refused.value.message
    assert refused.value.hint and "at most the size (0.002 m)" in refused.value.hint and "leave min_size out" in refused.value.hint


def test_a_gmsh_option_that_does_not_exist_is_named(shop):
    """It ended as gmsh_error "Could not set option" with the hint to try another size or straight-sided elements, which fail the same way."""
    with pytest.raises(MeshError) as refused:
        go(shop.ws, "mesh.generate", geometry_id=shop.bar, size="7 mm", mesher="auto", extra={"gmsh_options": {"Mesh.NoSuchOption": 1}})
    error = refused.value
    assert error.code == "gmsh_option" and "Gmsh has no number option 'Mesh.NoSuchOption'" in error.message
    assert "extra['gmsh_options']" in error.hint and "another size or mesher does not help" in error.hint
    assert "fTetWild" not in error.message and "both meshers failed" not in error.message  # the fallback was not tried for it
    made = go(shop.ws, "mesh.generate", geometry_id=shop.bar, size="7 mm", extra={"gmsh_options": {"Mesh.Algorithm3D": 1}})  # one that exists
    assert made.usable == "yes"


def test_a_mesh_from_the_store_shows_the_unknown_options_of_this_call_only(shop):
    """A mesh reused from the store showed the stored "Unknown options in 'extra' were ignored" line when the present call gave no extra."""
    line = "Unknown options in 'extra' were ignored: no_such_option"
    first = go(shop.ws, "mesh.generate", geometry_id=shop.bar, size="9 mm", extra={"no_such_option": 1})
    assert not first.reused and line in first.choices
    again = go(shop.ws, "mesh.generate", geometry_id=shop.bar, size="9 mm")
    assert again.mesh_id == first.mesh_id and again.reused and not any("Unknown options" in c for c in again.choices)
    other = go(shop.ws, "mesh.generate", geometry_id=shop.bar, size="9 mm", extra={"another_one": 2})
    assert other.mesh_id == first.mesh_id and other.reused and [c for c in other.choices if "Unknown options" in c] == [
        "Unknown options in 'extra' were ignored: another_one"]
    assert line in go(shop.ws, "mesh.info", mesh_id=first.mesh_id).choices  # the record of the mesh: the call that made it


def test_ftetwild_is_the_fallback_mesher_only_where_it_stepped_in(shop):
    """'The fallback mesher fTetWild moved the surface ...' on a mesh that was asked for with --mesher tetwild."""
    pytest.importorskip("pytetwild")
    made = go(shop.ws, "mesh.generate", geometry_id=shop.bar, fidelity="custom", size="5 mm", mesher="tetwild")
    assert made.usable == "ask_owner" and "fallback" not in made.verdict.lower()
    moved, = [point for point in made.ask_owner if "moved the surface" in point]
    assert moved.startswith("The mesher fTetWild, which was asked for, moved the surface by up to ") and "fTetWild was asked for." in made.why_this_mesher
    stored = open_mesh(shop.ws, made.mesh_id)
    stored.report.update(asked_mesher="auto", fallback={"code": "invalid_elements", "message": "3 elements are folded"})  # in memory only
    moved, = [point for point in summary(shop.ws, stored)["ask_owner"] if "moved the surface" in point]
    assert moved.startswith("The fallback mesher fTetWild moved the surface by up to ")
    stored.report.update(asked_mesher=None, fallback=None)  # a record that does not say: as before
    assert any(point.startswith("The fallback mesher fTetWild moved") for point in summary(shop.ws, stored)["ask_owner"])
