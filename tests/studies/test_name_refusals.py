"""A face name that is refused stops a study before it runs, and says why: a moved name is not a name that is missing."""

import sys

import pytest

from fea.core.geometry import FacesByName, FacesNearest
from fea.core.study import Fixed, ForceLoad, MaterialAssignment, StudySpec
from fea.core.testing import box_geometry, box_mesh
from fea.studies.describe import StudyFacts
from fea.studies.preflight import blocking, check_study

SIZE = (0.2, 0.02, 0.02)


@pytest.fixture
def part():
    """A box whose face 1 (x = 0) is named 'held' and face 2 (x = L) 'pulled'."""
    return box_geometry(SIZE, {1: "held", 2: "pulled"})


def study(part, held):
    return StudySpec(name="bar", type="static", geometry_id=part.id, materials=[MaterialAssignment(material="steel")], supports=[Fixed(faces=held)],
                     loads=[ForceLoad(faces=FacesByName(names=["pulled"]), vector=(100.0, 0.0, 0.0))])


def names(checks):
    return {c.name for c in blocking(checks)}


def test_good_names_resolve_with_and_without_a_rule(part):
    for rule in (None, {"by": "extreme", "direction": [-1, 0, 0]}):
        spec = study(part, FacesByName(names=["held"], rule=rule))
        facts = StudyFacts(spec, geometry=part)
        assert facts.face_ids(spec.supports[0].faces) == [1] and facts.names_refused(spec.supports[0].faces) is None
        assert not names(check_study(spec, geometry=part, mesh=box_mesh(SIZE, (10, 2, 2)))) & {"face_name_rule", "face_name_changed", "empty_selection"}


@pytest.mark.parametrize(("selector", "code"), [
    (FacesByName(names=["held"], rule={"by": "extreme", "direction": [1, 0, 0]}), "face_name_rule"),
    (FacesByName(names=["nobody"]), "empty_selection"),
])
def test_a_refused_name_fails_the_check_with_its_own_code(part, selector, code):
    spec = study(part, selector)
    assert StudyFacts(spec, geometry=part).face_ids(selector) is None
    found = [c for c in check_study(spec, geometry=part) if c.name == code]
    assert found and found[0].status == "fail" and "supports[0]" in f"{found[0].subject} {found[0].message}"
    assert not any(c.name == "unresolved_selector" and "supports[0]" in str(c.subject) for c in check_study(spec, geometry=part))


def test_a_rule_that_only_the_cad_shape_can_settle_is_not_a_refusal(part):
    facts = StudyFacts(study(part, FacesByName(names=["held"])), geometry=part)
    assert facts.names_refused(FacesNearest(point=(0.0, 0.0, 0.0))) is None


def test_an_engine_that_does_not_import_stops_the_study_in_place_of_leaving_checks_out(part, monkeypatch):
    spec, mesh = study(part, FacesByName(names=["held"])), box_mesh(SIZE, (10, 2, 2))
    assert "check_left_out" not in {c.name for c in check_study(spec, geometry=part, mesh=mesh)}
    monkeypatch.setitem(sys.modules, "fea.mesh.quality", None)  # what an import error of that module looks like
    left = [c for c in check_study(spec, geometry=part, mesh=mesh) if c.name == "check_left_out"]
    assert [(c.status, c.subject) for c in left] == [("fail", "fea.mesh.quality")] and "fea doctor" in left[0].hint
