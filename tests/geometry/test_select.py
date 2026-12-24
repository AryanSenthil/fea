"""Face and body selectors: exact picks, helpful errors, rules that survive design changes, suggestions."""

from __future__ import annotations

import logging
import math

import pytest

pytest.importorskip("OCP")

import test_inspect_parts as parts  # noqa: E402

from fea.core.errors import SelectionError  # noqa: E402
from fea.core.geometry import (  # noqa: E402
    BodiesAll,
    BodiesById,
    BodiesByName,
    FacesByCylinder,
    FacesByExtreme,
    FacesById,
    FacesByName,
    FacesByPlane,
    FacesInBox,
    FacesNearest,
)
from fea.core.study import (  # noqa: E402
    Contact,
    Fixed,
    Frictionless,
    LocalSize,
    MaterialAssignment,
    MeshRecipe,
    PressureLoad,
    StudySpec,
    StudyType,
    is_resolved,
    resolve_study,
)
from fea.geometry import select as gs  # noqa: E402

MM = parts.MM
T = parts.PLATE["T"]


def one(ids):
    assert len(ids) == 1, ids
    return ids[0]


@pytest.fixture(scope="module")
def plate(tmp_path_factory):
    """The default plate, with its .brep on disk (exact nearest-face distances)."""
    return parts.make_model(parts.plate_with_holes(), brep_dir=tmp_path_factory.mktemp("brep"), name="plate")


@pytest.fixture(scope="module")
def plate_no_brep():
    return parts.make_model(parts.plate_with_holes(), name="plate_nobrep")


@pytest.fixture(scope="module")
def ids(plate):
    """Face ids of the default plate, found from geometry."""
    exp = parts.plate_expected()
    bx, by, br, depth = parts.PLATE["blind"]
    return {
        "top": one(parts.faces_where(plate, normal=(0.0, 0.0, 1.0), centroid=tuple(c * MM for c in (*exp["top"][1:], T)))),
        "bottom": one(parts.faces_where(plate, normal=(0.0, 0.0, -1.0))),
        "floor": one(parts.faces_where(plate, surface_type="plane", centroid=(bx * MM, by * MM, (T - depth) * MM))),
        "hole3": one(parts.faces_where(plate, radius=3.0 * MM)),
        "hole4": one(parts.faces_where(plate, radius=4.0 * MM)),
        "blind": one(parts.faces_where(plate, radius=br * MM)),
        "x1": one(parts.faces_where(plate, normal=(1.0, 0.0, 0.0))),
        "y0": one(parts.faces_where(plate, normal=(0.0, -1.0, 0.0))),
    }


# ----------------------------------------------------------------- each selector
def test_by_id(plate):
    assert gs.resolve_faces(plate, FacesById(ids=[3, 1, 3])) == [1, 3]
    with pytest.raises(SelectionError, match="do not exist") as err:
        gs.resolve_faces(plate, FacesById(ids=[2, 99]))
    assert err.value.code == "selection_error" and err.value.details["unknown_ids"] == [99]
    with pytest.raises(SelectionError, match="no faces"):
        gs.resolve_faces(plate, FacesById(ids=[]))


def test_by_plane(plate, ids):
    assert gs.resolve_faces(plate, FacesByPlane(normal=(0, 0, 1))) == sorted([ids["top"], ids["floor"]])
    assert gs.resolve_faces(plate, FacesByPlane(normal=(0, 0, 5), offset="10 mm")) == [ids["top"]]
    assert gs.resolve_faces(plate, FacesByPlane(normal=(0, 0, 1), offset="4 mm")) == [ids["floor"]]
    assert gs.resolve_faces(plate, FacesByPlane(normal=(0.001, 0, 1), offset="10 mm")) == [ids["top"]]  # 0.06 deg tilt
    with pytest.raises(SelectionError, match="off by 2 mm") as err:
        gs.resolve_faces(plate, FacesByPlane(normal=(0, 0, 1), offset="12 mm"))
    closest = err.value.details["closest"]
    assert closest[0]["id"] == ids["top"] and len(closest) == gs.N_CLOSEST
    with pytest.raises(SelectionError, match="has no direction"):
        gs.resolve_faces(plate, FacesByPlane(normal=(0, 0, 0)))


def test_by_extreme(plate, ids):
    assert gs.resolve_faces(plate, FacesByExtreme(direction=(0, 0, 1))) == [ids["top"]]
    assert gs.resolve_faces(plate, FacesByExtreme(direction=(0, 0, -1))) == [ids["bottom"]]
    assert gs.resolve_faces(plate, FacesByExtreme(direction=(2, 0, 0))) == [ids["x1"]]
    with pytest.raises(SelectionError, match="no planar face faces") as err:
        gs.resolve_faces(plate, FacesByExtreme(direction=(1, 1, 0)))
    assert "45 deg away" in err.value.message


def test_extreme_spans_coplanar_faces_of_two_bodies():
    model = parts.make_model(parts.compound(parts.box(10.0, 10.0, 5.0), parts.box(10.0, 10.0, 5.0, origin=(20.0, 0.0, 0.0))))
    tops = gs.resolve_faces(model, FacesByExtreme(direction=(0, 0, 1)))
    assert len(tops) == 2 and {model.face(i).body for i in tops} == {1, 2}


def test_by_cylinder(plate, ids):
    assert gs.resolve_faces(plate, FacesByCylinder(radius="3 mm", holes_only=True)) == [ids["hole3"]]
    assert gs.resolve_faces(plate, FacesByCylinder(radius=0.004)) == [ids["hole4"]]
    assert gs.resolve_faces(plate, FacesByCylinder(radius="2.5 mm", axis=(0, 0, -1), holes_only=True)) == [ids["blind"]]
    assert gs.resolve_faces(plate, FacesByCylinder(holes_only=True)) == sorted([ids["hole3"], ids["hole4"], ids["blind"]])
    with pytest.raises(SelectionError, match="diameter 6 mm") as err:  # a diameter typed as a radius
        gs.resolve_faces(plate, FacesByCylinder(radius="6 mm", holes_only=True))
    assert err.value.details["closest"]
    with pytest.raises(SelectionError, match="has axis Z, not X"):
        gs.resolve_faces(plate, FacesByCylinder(radius="3 mm", axis=(1, 0, 0)))
    rod = parts.make_model(parts.cylinder(5.0, 20.0, (0.0, 0.0, 0.0)))
    with pytest.raises(SelectionError, match="is not a hole"):
        gs.resolve_faces(rod, FacesByCylinder(radius="5 mm", holes_only=True))
    box = parts.make_model(parts.box(1.0, 1.0, 1.0))
    with pytest.raises(SelectionError, match="no cylindrical faces"):
        gs.resolve_faces(box, FacesByCylinder())


def test_by_box(plate, ids):
    sel = FacesInBox(min=("11 mm", "16 mm", "-1 mm"), max=("19 mm", "24 mm", "11 mm"))
    assert gs.resolve_faces(plate, sel) == [ids["hole3"]]
    with pytest.raises(SelectionError, match="sticks out"):
        gs.resolve_faces(plate, FacesInBox(min=(0.0, 0.0, 0.0), max=(0.001, 0.001, 0.001)))
    with pytest.raises(SelectionError, match="not below max"):
        gs.resolve_faces(plate, FacesInBox(min=(1.0, 0.0, 0.0), max=(0.0, 1.0, 1.0)))


def test_nearest_exact(plate, ids):
    assert gs.resolve_faces(plate, FacesNearest(point=("50 mm", "10 mm", "10.5 mm"))) == [ids["top"]]
    assert gs.resolve_faces(plate, FacesNearest(point=("15 mm", "17.5 mm", "5 mm"))) == [ids["hole3"]]
    dists, exact = gs.face_distances(plate, (15 * MM, 17.5 * MM, 5 * MM))
    assert exact and math.isclose(dists[0][0], 0.5 * MM, rel_tol=1e-9)
    with pytest.raises(SelectionError, match="ambiguous") as err:  # on the edge between the top and the +x side
        gs.resolve_faces(plate, FacesNearest(point=("60 mm", "20 mm", "10 mm")))
    assert {t["id"] for t in err.value.details["tied"]} == {ids["top"], ids["x1"]}
    with pytest.raises(SelectionError, match="no face lies within"):
        gs.resolve_faces(plate, FacesNearest(point=("30 mm", "20 mm", "30 mm"), max_distance="5 mm"))
    assert gs.resolve_faces(plate, FacesNearest(point=("30 mm", "20 mm", "30 mm"), max_distance="25 mm")) == [ids["top"]]


def test_nearest_with_a_shape_passed_in(plate_no_brep):
    shape = parts.plate_with_holes()
    got = gs.resolve_faces(plate_no_brep, FacesNearest(point=("15 mm", "17.5 mm", "5 mm")), shape=shape)
    assert plate_no_brep.face(one(got)).radius == pytest.approx(3.0 * MM)


def test_nearest_without_the_shape_is_an_error_not_an_estimate(plate, plate_no_brep, caplog):
    """The estimate calls the top face the single nearest one over a hole, where the exact distances are a tie."""
    over_the_hole = FacesNearest(point=("15 mm", "20 mm", "10 mm"))  # centre of the r = 3 hole, at the top surface
    with pytest.raises(SelectionError, match="ambiguous"):
        gs.resolve_faces(plate, over_the_hole)  # exact: the top face and the hole wall are both 3 mm away
    with caplog.at_level(logging.WARNING, logger="fea.geometry.select"):
        with pytest.raises(SelectionError, match="cannot be told without the part's exact shape") as err:
            gs.resolve_faces(plate_no_brep, over_the_hole)
    assert "estimated" in caplog.text and err.value.details["exact"] is False and err.value.details["at_least"]
    _, exact = gs.face_distances(plate_no_brep, (0.05, 0.01, 0.0105))  # the estimates stay available to look at
    assert exact is False


def test_by_name_groups_typos_and_missing_names():
    shape = parts.plate_with_holes()
    probe = parts.make_model(shape)
    h3, h4 = one(parts.faces_where(probe, radius=3.0 * MM)), one(parts.faces_where(probe, radius=4.0 * MM))
    top = one(parts.faces_where(probe, normal=(0.0, 0.0, 1.0), surface_type="plane", n_edges=7))
    named = parts.make_model(shape, face_names={h3: "fixed_holes", h4: "fixed_holes", top: "load_top"})
    assert gs.resolve_faces(named, FacesByName(names=["fixed_holes"])) == sorted([h3, h4])
    assert gs.resolve_faces(named, {"by": "name", "names": ["load_top", "fixed_holes"]}) == sorted([h3, h4, top])
    with pytest.raises(SelectionError, match="did you mean") as err:
        gs.resolve_faces(named, FacesByName(names=["load_tp"]))
    assert err.value.details["similar"] == ["load_top"]
    with pytest.raises(SelectionError, match="did you mean"):
        gs.resolve_faces(named, FacesByName(names=["Load_Top"]))  # never matched loosely
    with pytest.raises(SelectionError, match="carries no face names"):
        gs.resolve_faces(probe, FacesByName(names=["load_top"]))


def test_face_name_on_two_bodies_is_ambiguous_until_qualified():
    model = parts.make_model(parts.two_boxes(), face_names={6: "top", 12: "top"}, body_names={1: "A", 2: "B"})
    with pytest.raises(SelectionError, match="ambiguous") as err:
        gs.resolve_faces(model, FacesByName(names=["top"]))
    assert err.value.details["bodies"] == [1, 2]
    assert gs.resolve_faces(model, FacesByName(names=["top@B"])) == [12]
    assert gs.resolve_faces(model, FacesByName(names=["top@1"])) == [6]


def test_dict_selectors_and_bad_selectors(plate, ids):
    assert gs.resolve_faces(plate, {"by": "cylinder", "radius": "3 mm", "holes_only": True}) == [ids["hole3"]]
    with pytest.raises(SelectionError, match="not a face selector"):
        gs.resolve_faces(plate, {"by": "colour", "value": "red"})
    with pytest.raises(SelectionError, match="not a body selector"):
        gs.resolve_bodies(plate, {"by": "volume"})


def test_resolve_bodies():
    model = parts.make_model(parts.two_boxes(), body_names={1: "A", 2: "B"})
    assert gs.resolve_bodies(model, BodiesAll()) == [1, 2]
    assert gs.resolve_bodies(model, BodiesById(ids=[2, 2])) == [2]
    assert gs.resolve_bodies(model, BodiesByName(names=["B", "A"])) == [1, 2]
    with pytest.raises(SelectionError, match="do not exist"):
        gs.resolve_bodies(model, BodiesById(ids=[3]))
    with pytest.raises(SelectionError, match="no body is named 'C'"):
        gs.resolve_bodies(model, BodiesByName(names=["C"]))
    twins = parts.make_model(parts.two_boxes(), body_names={1: "Body", 2: "Body"})
    with pytest.raises(SelectionError, match="ambiguous"):
        gs.resolve_bodies(twins, BodiesByName(names=["Body"]))


# ----------------------------------------------------------------- design changes
RULES = {
    "top": FacesByExtreme(direction=(0, 0, 1)),
    "bottom": FacesByExtreme(direction=(0, 0, -1)),
    "hole3": FacesByCylinder(radius="3 mm", holes_only=True),
    "hole4": FacesByCylinder(radius="4 mm", axis=(0, 0, 1), holes_only=True),
    "blind": FacesByCylinder(radius="2.5 mm", holes_only=True),
}


def test_rules_survive_moved_hole_thicker_plate_and_new_face_order():
    holes_b = ((12.0, 25.0, 3.0), (45.0, 20.0, 4.0))
    a = parts.make_model(parts.plate_with_holes(), name="variant_a")
    b = parts.make_model(parts.plate_with_holes(T=12.0, holes=holes_b, order=[2, 1, 0]), name="variant_b")
    picks = {}
    for label, model, t, hole3 in (("a", a, 10.0, (15.0, 20.0)), ("b", b, 12.0, (12.0, 25.0))):
        got = {k: one(gs.resolve_faces(model, sel)) for k, sel in RULES.items()}
        assert model.face(got["top"]).centroid[2] == pytest.approx(t * MM, rel=1e-12)
        assert model.face(got["bottom"]).centroid[2] == pytest.approx(0.0, abs=1e-15)
        f3 = model.face(got["hole3"])
        assert f3.axis_origin == pytest.approx((hole3[0] * MM, hole3[1] * MM, t / 2 * MM), rel=1e-12)
        assert model.face(got["hole4"]).radius == pytest.approx(4.0 * MM)
        assert model.face(got["blind"]).bbox[5] == pytest.approx(t * MM)
        picks[label] = got
    changed = [k for k in RULES if picks["a"][k] != picks["b"][k]]
    assert changed, "the variant was meant to renumber faces"
    # An offset rule written for variant A does not survive the thickness change: it fails loudly.
    with pytest.raises(SelectionError, match="off by 2 mm"):
        gs.resolve_faces(b, FacesByPlane(normal=(0, 0, 1), offset="10 mm"))


def test_removed_hole_raises_instead_of_guessing():
    c = parts.make_model(parts.plate_with_holes(holes=((45.0, 20.0, 4.0),)), name="variant_c")
    with pytest.raises(SelectionError, match="no cylindrical face matches radius 3 mm") as err:
        gs.resolve_faces(c, RULES["hole3"])
    msg = err.value.message
    assert "radius 2.5 mm" in msg and "radius 4 mm" in msg


# ----------------------------------------------------------------- descriptions, suggestions, cross-check
def test_describe_faces(plate, ids):
    box = parts.make_model(parts.box(40.0, 20.0, 10.0, origin=(0.0, 0.0, 2.0)), face_names={6: "lid"})
    d = {e["id"]: e for e in gs.describe_faces(box)}
    assert d[6] == {"id": 6, "name": "lid", "body": 1, "type": "plane",
                    "description": "plane, normal +Z, 40 x 20 mm, at z = 12 mm; outermost face along +Z"}
    p = {e["id"]: e for e in gs.describe_faces(plate)}
    assert p[ids["hole3"]]["description"] == "hole, radius 3 mm (diameter 6 mm), axis Z through (15, 20, 5) mm, length 10 mm"
    assert "96 % of that bounding rectangle" in p[ids["top"]]["description"]  # 60 x 40 less three circles
    assert "outermost" not in p[ids["floor"]]["description"]
    fillet = parts.make_model(parts.filleted_plate())
    texts = [e["description"] for e in gs.describe_faces(fillet)]
    assert any(t.startswith("cylinder, radius 3 mm") and "about 90 deg of arc" in t for t in texts)
    two = gs.describe_faces(parts.make_model(parts.two_boxes()), ids=[7])
    assert two[0]["description"].endswith("; body 2")
    with pytest.raises(SelectionError):
        gs.describe_faces(plate, ids=[0])


CASES = {
    "box": lambda: parts.box(40.0, 20.0, 10.0),
    "plate": parts.plate_with_holes,
    "fillet": parts.filleted_plate,
    "l_bracket": parts.l_bracket,
    "cylinder": lambda: parts.cylinder(5.0, 20.0, (10.0, -5.0, 3.0)),
    "split_hole": parts.split_hole_plate,
    "two_boxes": parts.two_boxes,
}


@pytest.mark.parametrize("with_shape", [False, True], ids=["data_only", "with_brep"])
@pytest.mark.parametrize("case", list(CASES))
def test_suggestions_round_trip(case, with_shape, tmp_path):
    model = parts.make_model(CASES[case](), brep_dir=tmp_path if with_shape else None, name=case)
    covered = 0
    for f in model.faces:
        suggestions = gs.suggest_selectors(model, f.id)
        for s in suggestions:
            assert gs.resolve_faces(model, s) == [f.id], (f.id, s)
            assert gs.resolve_faces(model, s.model_dump(mode="json")) == [f.id]  # survives JSON
        assert all(s.by != "nearest" for s in suggestions) or with_shape
        covered += bool(suggestions)
    assert covered == len(model.faces), f"{len(model.faces) - covered} faces got no suggestion"


def test_suggestions_prefer_change_tolerant_rules(plate, ids):
    top = gs.suggest_selectors(plate, ids["top"])
    assert top[0] == FacesByExtreme(direction=(0.0, 0.0, 1.0))
    hole = gs.suggest_selectors(plate, ids["hole3"])
    assert hole[0] == FacesByCylinder(radius=0.003, holes_only=True)
    assert any(s.by == "nearest" for s in hole)  # the .brep is on disk, so exact distances are available


def test_cross_check():
    shape = parts.plate_with_holes()
    probe = parts.make_model(shape)
    top = one(gs.resolve_faces(probe, FacesByExtreme(direction=(0, 0, 1))))
    bottom = one(gs.resolve_faces(probe, FacesByExtreme(direction=(0, 0, -1))))
    good = parts.make_model(shape, face_names={top: "load_top"})
    check = gs.cross_check(good, FacesByName(names=["load_top"]), FacesByExtreme(direction=(0, 0, 1)))
    assert check.status == "pass" and check.name == gs.CROSS_CHECK_NAME and check.value == 0.0
    moved = parts.make_model(shape, face_names={bottom: "load_top"})  # the name moved to another face
    check = gs.cross_check(moved, FacesByName(names=["load_top"]), FacesByExtreme(direction=(0, 0, 1)))
    assert check.status == "fail" and check.value == 2.0 and "may have moved" in check.message
    check = gs.cross_check(probe, FacesByName(names=["load_top"]), FacesByExtreme(direction=(0, 0, 1)))
    assert check.status == "fail" and "name-based selection failed" in check.message


# ----------------------------------------------------------------- whole study
def test_study_with_rule_selectors_resolves(plate, ids):
    spec = StudySpec(
        name="plate under pressure",
        type=StudyType.STATIC,
        materials=[MaterialAssignment(bodies=BodiesAll(), material="steel")],
        supports=[Fixed(faces=FacesByCylinder(radius="3 mm", holes_only=True)),
                  Frictionless(faces=FacesByExtreme(direction=(0, -1, 0)))],
        loads=[PressureLoad(faces={"by": "extreme", "direction": (0, 0, 1)}, magnitude="1 MPa")],
        contacts=[Contact(faces_a=FacesById(ids=[ids["hole4"]]), faces_b=FacesByCylinder(radius="2.5 mm"))],
        mesh=MeshRecipe(refinements=[LocalSize(faces=FacesNearest(point=("15 mm", "17.5 mm", "5 mm")), size="0.5 mm")]),
    )
    assert not is_resolved(spec)
    resolved = resolve_study(spec, *gs.resolver_for(plate))
    assert is_resolved(resolved)
    assert resolved.supports[0].faces.ids == [ids["hole3"]]
    assert resolved.supports[1].faces.ids == [ids["y0"]]
    assert resolved.loads[0].faces.ids == [ids["top"]]
    assert resolved.contacts[0].faces_b.ids == [ids["blind"]]
    assert resolved.mesh.refinements[0].faces.ids == [ids["hole3"]]
    assert resolved.materials[0].bodies.ids == [1]


def test_study_with_a_bad_rule_fails_before_any_solver(plate):
    spec = StudySpec(
        name="typo", type=StudyType.STATIC, materials=[MaterialAssignment(material="steel")],
        supports=[Fixed(faces=FacesByCylinder(radius="6 mm", holes_only=True))],
    )
    with pytest.raises(SelectionError, match="diameter 6 mm"):
        resolve_study(spec, *gs.resolver_for(plate))


def test_expected_count_catches_a_removed_twin_hole():
    twins = ((15.0, 20.0, 3.0), (45.0, 20.0, 3.0))
    both = parts.make_model(parts.plate_with_holes(holes=twins, blind=None), name="twins")
    rule = FacesByCylinder(radius="3 mm", holes_only=True)
    assert len(gs.resolve_faces(both, rule, expect=2)) == 2
    one_left = parts.make_model(parts.plate_with_holes(holes=twins[:1], blind=None), name="one_left")
    assert len(gs.resolve_faces(one_left, rule)) == 1  # without a count the rule still "works"
    with pytest.raises(SelectionError, match="picked 1 face .* but 2 were expected") as err:
        gs.resolve_faces(one_left, rule, expect=2)
    assert err.value.details["expected"] == 2
