"""Smaller elements around a point, the fTetWild envelope, and the promise that other recipes keep their meshes.

``golden_meshes.json`` holds the ids and array hashes that the code gave before point sizes and the envelope existed
(written by ``scratch/contract_growth/mesh_golden.py``).
"""

from __future__ import annotations

import hashlib
import importlib.metadata
import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

pytest.importorskip("OCP")
if importlib.util.find_spec("gmsh") is None:  # looked up, never imported: Gmsh must not load beside OCP
    pytest.skip("gmsh is not installed", allow_module_level=True)

import test_gmsh_parts as parts  # noqa: E402

import fea.commands._meshmake as make  # noqa: E402
from fea.core.errors import InputError, NotSupportedError  # noqa: E402
from fea.core.study import MeshRecipe  # noqa: E402
from fea.mesh.generate import POINT_SIZE_REACHED, generate_mesh, mesh_id_for, point_size_report  # noqa: E402
from fea.mesh.recipes import resolve_recipe  # noqa: E402
from fea.mesh.tetwild import agreed_envelope, generate_mesh_tetwild  # noqa: E402

GOLDEN = json.loads(Path(__file__).with_name("golden_meshes.json").read_text(encoding="utf-8"))
MM = parts.MM
FAR = 0.005  # m, the size away from the point
#: The sphere against the same sphere of a part meshed at the fine size throughout: measured within 4.6 percent.
SAME_AS_GLOBAL = 0.08
#: On the curved outside of the tube, in its bore, on its rim and inside its wall (mm).
ON_TUBE = {"outside": (30, 0, 20), "bore": (0, 20, 20), "rim": (0, 30, 40), "wall": (-25, 0, 20)}


def at(point_mm, size, radius=None):
    return {"point": [c * MM for c in point_mm], "size": size * MM, "radius": None if radius is None else radius * MM}


def arrays_hash(mesh) -> str:
    h = hashlib.sha256()
    for name in ("nodes", "tets", "tet_body", "tris", "tri_face", "tri_tet", "tri_local"):
        a = getattr(mesh, name)
        h.update(f"{name}{a.dtype.str}{a.shape}".encode())
        h.update(a.tobytes())
    return h.hexdigest()


# ------------------------------------------------------------------------------------ recipes without the new fields
@pytest.mark.skipif(importlib.metadata.version("gmsh") != GOLDEN["gmsh"], reason="the stored meshes are of another Gmsh version")
@pytest.mark.parametrize("name", list(GOLDEN["meshes"]))
def test_a_recipe_without_the_new_fields_gives_the_mesh_it_gave_before(name):
    old = GOLDEN["meshes"][name]
    model, recipe = parts.model(old["part"]), MeshRecipe.model_validate(old["recipe"])
    resolved = resolve_recipe(model, recipe)
    assert mesh_id_for(model, resolved) == old["mesh_id"]
    assert hashlib.sha256(json.dumps(resolved.model_dump(mode="json"), sort_keys=True).encode()).hexdigest() == old["resolved"]
    mesh = generate_mesh(model, recipe)
    assert arrays_hash(mesh) == old["arrays"] and "point_sizes" not in mesh.meta


def tetwild_id(monkeypatch, recipe: MeshRecipe, envelope: float | None) -> str:
    """The id the fTetWild path gives, read before it meshes."""
    class Stop(Exception):
        pass

    seen, real = [], make.content_id

    def spy(prefix, inputs):
        seen.append(real(prefix, inputs))
        raise Stop

    monkeypatch.setattr(make, "content_id", spy)
    model = parts.model("tube")
    with pytest.raises(Stop):
        make.run_tetwild(SimpleNamespace(), model, recipe, resolve_recipe(model, recipe), envelope=envelope, timeout=None, reuse=True, start=0.0)
    monkeypatch.undo()
    return seen[0]


@pytest.mark.skipif(importlib.metadata.version("pytetwild") != GOLDEN["pytetwild"], reason="the stored ids are of another fTetWild version")
def test_ids_of_the_fallback_mesher(monkeypatch):
    plain = MeshRecipe(size=FAR)
    assert tetwild_id(monkeypatch, plain, None) == GOLDEN["tetwild"]["default"]
    assert tetwild_id(monkeypatch, plain, 2e-5) == GOLDEN["tetwild"]["envelope"]
    # in the recipe it is the same request as with the argument, and another one than without
    assert tetwild_id(monkeypatch, MeshRecipe(size=FAR, envelope=2e-5), None) == GOLDEN["tetwild"]["envelope"] != GOLDEN["tetwild"]["default"]
    assert tetwild_id(monkeypatch, MeshRecipe(size=FAR, envelope=3e-5), None) not in GOLDEN["tetwild"].values()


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


def test_ftetwild_refuses_point_sizes_and_gmsh_says_it_has_no_envelope():
    model = parts.model("tube")
    with pytest.raises(NotSupportedError, match="around a point") as caught:
        generate_mesh_tetwild(model, MeshRecipe(size=FAR, point_sizes=[at((30, 0, 20), 1)]))
    assert caught.value.code == "input_not_supported"
    assert any("fTetWild mesher only" in n for n in resolve_recipe(model, MeshRecipe(envelope=1e-5)).notes)


def test_ftetwild_uses_the_envelope_of_the_recipe():
    pytest.importorskip("pytetwild")
    mesh = generate_mesh_tetwild(parts.model("box"), MeshRecipe(size=0.02, envelope=3e-4))
    assert mesh.meta["envelope_m"] == pytest.approx(3e-4)
