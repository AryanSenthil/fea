"""``load_shape=False`` of the face rules: never loads the CAD shape, and answers only what the record proves."""

import pytest

from fea.core.errors import InputError, SelectionError
from fea.core.geometry import (
    FacesByCylinder,
    FacesByExtreme,
    FacesById,
    FacesByName,
    FacesByPlane,
    FacesInBox,
    FacesNearest,
)
from fea.core.workspace import Workspace
from fea.geometry import select as gs
from fea.geometry import store
from fea.geometry.fixtures import build
from fea.geometry.gate import GateOptions

RULES = [
    FacesById(ids=[1, 3]),
    FacesByCylinder(radius="4 mm", holes_only=True),
    FacesByPlane(normal=(0, 0, 1)),
    FacesByExtreme(direction=(0, 0, 1)),
    FacesByExtreme(direction=(-1, 0, 0)),
    FacesInBox(min=(-1, -1, -1), max=(1, 1, 1)),
    FacesByName(names=["load"]),
]


@pytest.fixture(scope="module")
def stored(tmp_path_factory):
    folder = tmp_path_factory.mktemp("load_shape")
    return store.import_step(build("l_bracket", folder).step_path, Workspace(folder / "ws").ensure(), gate_options=GateOptions(isolation="inline"))


@pytest.fixture
def loads(monkeypatch):
    """Counts how often the shape is loaded; the real loader still runs."""
    seen, real = [], gs._load_model_shape
    monkeypatch.setattr(gs, "_load_model_shape", lambda *a, **k: seen.append(1) or real(*a, **k))
    return seen


@pytest.mark.parametrize("rule", RULES, ids=lambda r: r.by)
def test_most_rules_give_the_same_faces_without_the_shape(stored, loads, rule):
    without = gs.resolve_faces(stored, rule, load_shape=False)
    assert loads == [] and without == gs.resolve_faces(stored, rule) != []


def test_nearest_is_refused_with_the_command_to_use_and_loads_by_default(stored, loads):
    rule = FacesNearest(point=stored.face(5).centroid)
    with pytest.raises(SelectionError) as e:
        gs.resolve_faces(stored, rule, load_shape=False)
    assert loads == [] and isinstance(e.value, InputError)
    assert e.value.code == gs.NEEDS_SHAPE_CODE == "needs_cad_shape" and "geometry.highlight" in e.value.hint
    assert e.value.details["selector"]["by"] == "nearest"
    exact = gs.resolve_faces(stored, rule)
    assert exact == [5] and loads != []  # the default is unchanged
    # a shape the caller already has is used, whatever load_shape says
    shape = store.load_shape(stored)
    loads.clear()
    assert gs.resolve_faces(stored, rule, shape=shape, load_shape=False) == exact and loads == []


def test_nearest_is_answered_when_the_boxes_prove_it(stored, loads):
    """Only for a small face far from all others, so hardly ever on a real part."""
    far = stored.face(3).model_copy(update={"bbox": (1.0, 1.0, 1.0, 1.001, 1.001, 1.001)})
    apart = stored.model_copy(update={"faces": [far if f.id == 3 else f for f in stored.faces]})
    assert gs.resolve_faces(apart, FacesNearest(point=(1.0, 1.0, 1.0)), load_shape=False) == [3] and loads == []


def test_suggestions_without_the_shape_pick_exactly_the_face(stored, loads):
    for f in stored.faces:
        rules = gs.suggest_selectors(stored, f.id, load_shape=False)
        assert rules and all(gs.resolve_faces(stored, r, load_shape=False) == [f.id] for r in rules)
    distances, exact = gs.face_distances(stored, (0.0, 0.0, 0.0), load_shape=False)
    assert loads == [] and not exact and len(distances) == len(stored.faces)
