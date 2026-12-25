"""Face names held against rules at the import, and names that a repair took off their face."""

from __future__ import annotations

import json

import pytest

pytest.importorskip("OCP")

import test_importer_parts as parts  # noqa: E402

from fea.core.errors import InputError, SelectionError  # noqa: E402
from fea.core.geometry import FacesByExtreme, FacesById, FacesByName  # noqa: E402
from fea.geometry import heal, select, store  # noqa: E402
from fea.geometry.gate import GateOptions  # noqa: E402
from fea.geometry.heal import HealOptions  # noqa: E402

INLINE = GateOptions(isolation="inline")
TOP = {"by": "extreme", "direction": [0, 0, 1]}
RIGHT = {"by": "extreme", "direction": [1, 0, 0]}


@pytest.fixture(scope="module")
def box(tmp_path_factory):
    return parts.write_step(parts.box(), tmp_path_factory.mktemp("rules") / "box.step", face_names=parts.BOX_FACE_NAMES)


@pytest.fixture
def repaired(tmp_path, workspace, monkeypatch):
    """A block repaired at the import, by a repair that joins its 'load' face with a neighbour that has no name.

    No file made here loses a face in OpenCascade's repair, so the record of which face became which is altered on the way.
    The repair itself (one face of the file is inside out) is real.
    """
    good = parts.write_step(parts.box(), tmp_path / "good.step", face_names={1: "kept", 2: "load", 3: "turned"})
    path = parts.flip_face_in_step(good, tmp_path / "flipped.step", "turned")
    real = store.heal_shape_detailed

    def joining(shape, options=None):
        result = real(shape, options)
        result.face_map[2] = result.face_map[4]
        return result

    monkeypatch.setattr(store, "heal_shape_detailed", joining)
    model = store.import_step(path, workspace, heal="apply", gate_options=INLINE, heal_options=HealOptions(approved_beyond_tolerance=True))
    assert any(h.applied and h.operation == "flip_face" for h in model.healing)
    return model


def named(model, code):
    return [c for c in model.gate.checks if c.code == code]


def test_names_that_agree_with_their_rules_pass(box, workspace):
    model = store.import_step(box, workspace, gate_options=INLINE, face_rules={"top face": TOP, "x_max": RIGHT})
    checks = named(model, "face_name_rule")
    assert model.gate.passed and len(checks) == 2 and all(c.passed and c.severity == "fail" for c in checks)
    assert checks[0].details["by_name"] == checks[0].details["by_rule"] == checks[0].where
    log = json.loads((workspace.geometry_dir(model.id) / "import.json").read_text(encoding="utf-8"))
    assert set(log["options"]["face_rules"]) == {"top face", "x_max"}
    again = store.import_step(box, workspace, gate_options=INLINE, face_rules={"x_max": RIGHT, "top face": TOP})
    assert again.id == model.id  # the order says nothing


@pytest.mark.parametrize(("name", "rule"), [("top face", RIGHT), ("absent", TOP), ("top face", {"by": "cylinder", "radius": 0.004})])
def test_a_name_and_a_rule_that_disagree_stop_the_part_by_name(box, workspace, name, rule):
    """Another face, a name that is not there, and a rule that picks nothing."""
    model = store.import_step(box, workspace, gate_options=INLINE, face_rules={name: rule})
    (check,) = named(model, "face_name_rule")
    assert not model.gate.passed and not check.passed and f"'{name}'" in check.message and check.details["name"] == name


@pytest.mark.parametrize("rule", [{"by": "id", "ids": [1]}, {"by": "name", "names": ["top face"]}, {"by": "extreme"}, 3])
def test_a_rule_that_cannot_vouch_for_a_name_is_refused(box, workspace, rule):
    with pytest.raises(InputError) as err:
        store.import_step(box, workspace, gate_options=INLINE, face_rules={"top face": rule})
    assert err.value.code == "bad_face_rule" and "'top face'" in err.value.message


def test_an_import_without_rules_has_the_id_it_had():
    plain = store.geometry_id("ab" * 32, gate_options=INLINE)
    assert store.geometry_id("ab" * 32, gate_options=INLINE, face_rules={}) == plain
    assert store.geometry_id("ab" * 32, gate_options=INLINE, face_rules={"top face": TOP}) != plain


def test_a_name_changed_by_a_repair_is_told_by_name(repaired, workspace):
    model = repaired
    assert model.gate.passed  # a warning: the part can be used, the name cannot
    (check,) = named(model, "face_names_changed")
    assert check.severity == "warn" and not check.passed and "'load'" in check.message and set(check.details["names"]) == {"load"}
    assert select.resolve_faces(model, FacesByName(names=["kept"]))
    for text in ("load", "load@1"):
        with pytest.raises(SelectionError) as err:
            select.resolve_faces(model, FacesByName(names=[text]))
        assert err.value.code == "face_name_changed" and "'load'" in err.value.message and "repair" in err.value.message
    # a stored part says the same after it is loaded again
    with pytest.raises(SelectionError, match="'load'"):
        select.resolve_faces(store.load_geometry(workspace, model.id), FacesByName(names=["load"]))
    assert select.resolve_faces(model, FacesById(ids=[1])) == [1] and select.resolve_faces(model, FacesByExtreme(direction=(0, 0, 1)))


def test_a_study_is_told_the_changed_name_before_a_solve(repaired):
    from fea.commands import _studyio
    from fea.core.study import StudySpec

    study = StudySpec.model_validate({
        "name": "held", "type": "static", "geometry_id": repaired.id, "materials": [{"material": "steel"}],
        "supports": [{"kind": "fixed", "faces": {"by": "name", "names": ["load"]}}],
    })  # fmt: skip
    with pytest.raises(SelectionError) as err:
        _studyio.require_resolved(_studyio.resolve(study, repaired))
    assert "'load'" in err.value.message and "supports" in err.value.message and "repair" in err.value.message


def test_which_names_count_as_changed():
    names = {1: "a", 2: "b", 3: "c", 4: "c", 5: "d", 6: "e"}
    # a and b are joined; one of the two c faces is gone; d is split; e is numbered anew
    changed = heal.changed_names(names, {1: [1], 2: [1], 3: [2], 4: [], 5: [3, 4], 6: [5]})
    assert set(changed) == {"a", "b", "c"}
    assert "joined" in changed["a"]["what"] and "'b'" in changed["a"]["what"] and changed["b"]["faces_after"] == []
    assert "1 of the 2" in changed["c"]["what"] and changed["c"]["faces_after"] == [2]
    assert set(heal.changed_names({1: "a"}, {1: [1], 2: [1]})) == {"a"}  # joined with a face that has no name
    assert heal.changed_names(names, {i: [i] for i in names}) == {}


def test_a_selection_by_name_is_held_against_its_own_rule(box, workspace):
    """The same check at a selection: the name counts only while the rule beside it picks the same faces."""
    model = store.import_step(box, workspace, gate_options=INLINE)
    plain = select.resolve_faces(model, FacesByName(names=["top face"]))
    assert select.resolve_faces(model, FacesByName(names=["top face"], rule=TOP)) == plain
    with pytest.raises(SelectionError) as other:
        select.resolve_faces(model, FacesByName(names=["top face"], rule=RIGHT))
    assert other.value.code == "face_name_rule" and other.value.details["by_name"] == plain != other.value.details["by_rule"]
    with pytest.raises(SelectionError) as nothing:
        select.resolve_faces(model, FacesByName(names=["top face"], rule={"by": "cylinder", "radius": 0.004}))
    assert nothing.value.code == "face_name_rule"
    for rule in ({"by": "id", "ids": [1]}, {"by": "name", "names": ["top face"]}):  # cannot vouch for a name
        with pytest.raises(ValueError, match="rule"):
            FacesByName(names=["top face"], rule=rule)


def test_a_selector_without_a_rule_is_written_as_before():
    assert FacesByName(names=["a"]).model_dump(mode="json") == {"by": "name", "names": ["a"]}
    assert FacesByName(names=["a"], rule=TOP).model_dump(mode="json")["rule"]["by"] == "extreme"


def test_the_description_of_a_study_does_not_pass_over_the_rule(box, workspace):
    from fea.core.study import StudySpec
    from fea.studies.describe import StudyFacts, faces_text

    model = store.import_step(box, workspace, gate_options=INLINE)
    study = StudySpec.model_validate({"name": "held", "type": "static", "geometry_id": model.id, "materials": [{"material": "steel"}]})
    facts = StudyFacts(study, geometry=model)
    good, bad = (FacesByName(names=["top face"], rule=rule) for rule in (TOP, RIGHT))
    assert facts.face_ids(good) == select.resolve_faces(model, good) and facts.face_ids(bad) is None
    assert "held against the rule: the outermost planar faces" in faces_text(None, facts, bad)
