"""What a run says was "given in the study and not used" about the mesh is built from what the study itself holds.

The run puts the recipe of the mesh into the study. Where that recipe was changed on the way (a rule settled to face ids, 'curved'
set to what the mesher made), the runner read the change as a setting of the study that the mesh was not made with.
"""

from __future__ import annotations

import pytest
from mesh_shop import bring_in, go
from test_study_parts import FIXED, ask, bar_study, job, own_copy, study_shop

from fea.results.store import result_info

HOLE = {"faces": {"by": "cylinder", "radius": "10 mm", "holes_only": True}, "size": "2.3 mm"}
PULL = {"kind": "force", "faces": {"by": "name", "names": ["load"]}, "vector": ["1 kN", 0, 0]}


@pytest.fixture(scope="module")
def shop(tmp_path_factory):
    own = own_copy(study_shop(tmp_path_factory), tmp_path_factory.mktemp("mesh_asked"))
    own.plate = bring_in(own.ws, own.folder, ["plate_with_hole"])["plate_with_hole"]
    own.holed = go(own.ws, "mesh.generate", geometry_id=own.plate, fidelity="custom", size="6 mm", refinements=[HOLE]).mesh_id
    return own


def not_used(shop, study_id, mesh_id, **more):
    """Run it; every place where the result or the answer says that a setting was given and not used."""
    done, _ = job(shop.ws, "study.run", study_id=study_id, mesh_id=mesh_id, **more)
    assert done.state == "succeeded", done.error
    info = result_info(shop.ws, done.result["result_id"])
    said = [c["message"] for c in [*info["checks"], *info["confidence"]["checks"]] if c["name"] in ("settings_not_used", "mesh_settings_not_used")]
    said += [a["text"] for a in info["assumptions"] if "not used" in a["text"]]
    said += [t for t in [*done.result["warning_texts"], *done.result["notes"], *info["provenance"]["notes"]] if "not used" in t]
    return [text for text in said if "mesh" in text], info


def plate_study(shop, name: str, **more) -> str:
    made = ask(shop.ws, "study.create", name=name, type="static", geometry_id=shop.plate, material="steel")
    ask(shop.ws, "study.update", study_id=made.study_id, add={"supports": [FIXED], "loads": [PULL]}, **more)
    return made.study_id


def test_a_fallback_mesh_and_a_study_without_mesh_settings_say_nothing_of_curved(shop):
    """It said "mesh.curved = False given in the study and not used (the mesh of this run was made with True)"."""
    pytest.importorskip("pytetwild")
    wild = ask(shop.ws, "mesh.generate", geometry_id=shop.bar, fidelity="custom", size="4 mm", mesher="tetwild").mesh_id
    study_id = bar_study(shop, "No mesh settings, fallback mesh")
    seen = ask(shop.ws, "study.check", study_id=study_id, mesh_id=wild, detail="assumptions")
    assert not [a.text for a in seen.assumptions if "not used" in a.text and "mesh" in a.text] and not [f.name for f in seen.findings if f.name == "mesh_settings_not_used"]
    assert any("straight-sided" in a.text and "this mesher makes no curved ones" in a.text for a in seen.assumptions)  # said as a fact of the mesh
    assert any("straight-sided TET10" in line for line in ask(shop.ws, "study.check", study_id=study_id, mesh_id=wild, detail="description").description)
    said, info = not_used(shop, study_id, wild, owner_accepts_mesh=True)
    assert said == [] and not [name for name in info["provenance"].get("settings_not_used") or {} if name.startswith("mesh.")]
    assert any("straight-sided" in a["text"] for a in info["assumptions"])
    # a study that really asks for another mesh is still told so, once it runs on this one
    asking = bar_study(shop, "Asks for 1 mm", mesh={"size": "1 mm"})
    said, info = not_used(shop, asking, wild, owner_accepts_mesh=True)
    assert any("mesh.size = 1 mm" in text for text in said) and not any("mesh.curved" in text for text in said)


def test_a_local_size_by_a_rule_that_the_mesh_was_made_with_is_not_called_missing(shop):
    """It said "mesh.refinements (1) (the mesh of this run was made without these sizes on faces)" beside the row with that size."""
    study_id = plate_study(shop, "No mesh settings, hole refined")
    seen = ask(shop.ws, "study.check", study_id=study_id, mesh_id=shop.holed, detail="assumptions")
    assert not [a.text for a in seen.assumptions if "not used" in a.text and "mesh" in a.text]
    said, info = not_used(shop, study_id, shop.holed)
    assert said == [] and any("The element size is 2.3 mm on" in a["text"] for a in info["assumptions"])  # where the local size is, the record of the mesh says
    assert info["study"]["mesh"]["size"] == pytest.approx(0.006) and not [name for name in info["provenance"].get("settings_not_used") or {} if name.startswith("mesh.")]
    # the study asks for the same local size, by the same rule: it was used
    same = plate_study(shop, "The same rule", mesh={"size": "6 mm", "refinements": [HOLE]})
    said, _ = not_used(shop, same, shop.holed)
    assert said == []
    # and for another one: said, and true
    other = plate_study(shop, "Another local size", mesh={"size": "6 mm", "refinements": [{**HOLE, "size": "1.1 mm"}]})
    said, _ = not_used(shop, other, shop.holed)
    assert said and all("mesh.refinements" in text or "local sizes on faces" in text for text in said), said
