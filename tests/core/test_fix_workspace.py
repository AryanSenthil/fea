"""Workspace ids: content ids that cannot collide by concatenation, and folder helpers that stay inside the workspace."""

import numpy as np
import pytest

from fea.core.errors import InputError
from fea.core.workspace import Workspace, content_id


# --------------------------------------------------------------------------- content ids (review finding 4)
@pytest.mark.parametrize(("a", "b"), [
    ((1, 23), (12, 3)),  # the review's example: both used to hash the text "123"
    ((1, 2.5), (12.5,)),
    ((b"ab", b"c"), (b"a", b"bc")),
    ((b"ab",), ("ab",)),
    ((b"1", 2), (b"12",)),
    ((1, b"2"), (12,)),
    ((True, None), ("truenull",)),
    ((1, 2), ([1, 2],)),
    ((b'"a"',), ("a",)),  # bytes that spell the JSON text of another part
    ((b"1;",), (1,)),
])
def test_content_id_tells_part_sequences_apart(a, b):
    assert content_id("x", *a) != content_id("x", *b)


def test_content_id_reads_an_array_by_its_values():
    a = np.arange(5000)
    b = a.copy()
    b[2500] += 1  # str() of a long array leaves the middle out, so the two used to hash alike
    assert content_id("x", a) != content_id("x", b)
    assert content_id("x", {"k": a}) != content_id("x", {"k": b})
    assert content_id("x", a) == content_id("x", a.copy())
    assert content_id("x", a.astype(np.int32)) != content_id("x", a.astype(np.int64))
    assert content_id("x", a.reshape(50, 100)) != content_id("x", a)


def test_content_id_is_deterministic():
    part = {"b": [1, 2.5, "x"], "a": {"n": None}}
    assert content_id("geo", "sha", part) == content_id("geo", "sha", {"a": {"n": None}, "b": [1, 2.5, "x"]})
    assert content_id("geo", "sha", part).startswith("geo_") and len(content_id("geo", "sha", part)) == 4 + 12


def test_ids_of_existing_cache_entries_did_not_change():
    """Text, list and dict parts hash as before the fix (values recorded from the old code), so stored geometry,
    mesh and render ids stay valid."""
    options = {"version": 3, "expect_bodies": None, "heal": "auto", "gate": {"min_edge": 1e-6, "angles": [1, 2.5]},
               "heal_options": None}
    assert content_id("geo", "ab" * 32, options) == "geo_20773b38316c"  # fea.geometry.store: (sha256 text, options)
    mesh_key = {"mesher": "gmsh", "gmsh": "4.15.0", "faces": [(1, 1), (2, 1)], "unit_scale_to_m": 0.001,
                "recipe": {"size": 0.005, "curved": True}}
    assert content_id("mesh", mesh_key) == "mesh_5ea6d3809924"  # fea.mesh.generate: one dict
    view = {"result_id": "result_ab12", "field": "stress", "view": "iso", "size": [1280, 720]}
    assert content_id("v", view) == "v_2c5a2c174d67"  # fea.commands.render: one dict
    assert content_id("x") == "x_e3b0c44298fc"


# --------------------------------------------------------------------------- folder helpers (review finding 27)
HELPERS = ("geometry_dir", "mesh_dir", "study_dir", "result_dir", "run_dir")
BAD_IDS = [
    r"D:\other", r"..\geometry", "../geometry/x", "/abs", r"\\server\share\x", "a/b", r"a\b", "", ".", "..", "...", " ",
    "C:rel", "a:b", "x\x00y", " lead", "trail ", "dot.", "..\\..\\..\\Windows", None, 7,
]


@pytest.mark.parametrize("helper", HELPERS)
@pytest.mark.parametrize("bad", BAD_IDS)
def test_an_id_that_is_not_one_folder_name_is_refused(tmp_path, helper, bad):
    ws = Workspace(tmp_path / "ws")
    with pytest.raises(InputError) as err:
        getattr(ws, helper)(bad)
    assert err.value.code == "bad_id"


@pytest.mark.parametrize(("helper", "folder"), [
    ("geometry_dir", "geometry"), ("mesh_dir", "meshes"), ("study_dir", "studies"), ("result_dir", "results"),
    ("run_dir", "runs"),
])
@pytest.mark.parametrize("good", ["geo_20773b38316c", "job_3f9a1c2b7d", "old_v1", "my-result.2", "a", "0", "mesh abc"])
def test_a_plain_id_maps_to_its_folder(tmp_path, helper, folder, good):
    # "my-result.2" was "My-Result.2": an id with a capital letter is refused now (the test below)
    ws = Workspace(tmp_path / "ws")
    path = getattr(ws, helper)(good)
    assert path == ws.root / folder / good and path.parent == ws.root / folder


# --------------------------------------------------------------------------- ids are lower case (fourth round, contract on ids)
@pytest.mark.parametrize("helper", HELPERS)
@pytest.mark.parametrize(("given", "written"), [
    ("GEO_2CA9A73C147D", "geo_2ca9a73c147d"), ("Mesh_0c3eeb6a60b5", "mesh_0c3eeb6a60b5"), ("STUDY_6C67A0044F", "study_6c67a0044f"),
    ("res_7aa4b3d66a ", "res_7aa4b3d66a"), (" res_7aa4b3d66a", "res_7aa4b3d66a"), ("\tjob_3F9A ", "job_3f9a"), ("My-Result.2", "my-result.2"),
])
def test_an_id_with_a_capital_letter_or_a_space_around_it_is_refused_with_the_lower_case_form(tmp_path, helper, given, written):
    """Windows opens the folder 'geo_abc' for 'GEO_ABC' too, while what depends on an item and which job uses it are
    compared as text: the capital spelling deleted a part that had a mesh and a study."""
    ws = Workspace(tmp_path / "ws").ensure()
    getattr(ws, helper)(written).mkdir(parents=True)  # the item exists under its stored spelling
    with pytest.raises(InputError) as err:
        getattr(ws, helper)(given)
    assert err.value.code == "bad_id" and "written in lower case, with nothing around it" in err.value.message
    assert err.value.hint == f"write '{written}'"
    assert getattr(ws, helper)(written).is_dir()  # and the hint works


def test_is_id_knows_an_id_as_the_stores_write_it():
    from fea.core.workspace import content_id, is_id, new_id

    assert is_id(new_id("res")) and is_id(new_id("job")) and is_id(content_id("geo", "x")) and is_id("r-1") and is_id("0")
    for other in ("Res_1", "res_1 ", " res_1", "", "res/1", "..", "res.1", "res 1", None, 7, "x" * 129):
        assert not is_id(other), other
