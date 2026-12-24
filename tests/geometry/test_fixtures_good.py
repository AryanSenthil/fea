"""Good test parts: valid solids, closed-form volumes, and names that survive a STEP round trip."""

from __future__ import annotations

import pytest

pytest.importorskip("OCP")

from fea.geometry.fixtures import FixtureFile, build, catalog, read_step  # noqa: E402
from fea.geometry.fixtures import _occ as o  # noqa: E402
from fea.geometry.fixtures.catalog import _resolve_params  # noqa: E402

VOLUME_RTOL = 1e-9  # closed form vs OCCT's integral, relative
AREA_RTOL = 1e-9  # named-face area after the round trip, relative
CENTROID_ATOL = 1e-9  # m, named-face centroid after the round trip
BBOX_ATOL = 1e-9  # m

GOOD_CASES: list[tuple[str, dict]] = [(name, {}) for name, s in catalog().items() if s.kind == "good"] + [
    ("plate_with_hole", {"symmetry": "quarter"}),
    ("thick_cylinder", {"symmetry": "quarter"}),
    ("two_plate_assembly", {"gap": 0.5}),
    ("two_plate_assembly", {"gap": -0.5}),
    ("slender_column", {"depth": 10.0}),
    ("l_bracket", {"n_holes": 1}),
    ("l_bracket", {"fillet_radius": 0.0}),
    ("stepped_shaft", {"fillet_radius": 0.0}),
    ("thin_wall_box", {"floor": 5.0}),
    ("ribbed_plate", {"rib_count": 1}),
    ("ball_cut", {"cut": "none"}),
    ("ball_cut", {"cut": "poles_on_rim"}),
    ("ball_cut", {"cut": "pole_on_corner"}),
]
IDS = [name + "".join(f"-{k}={v}" for k, v in p.items()) for name, p in GOOD_CASES]


@pytest.fixture(scope="module")
def out_dir(tmp_path_factory):
    return tmp_path_factory.mktemp("good_parts")


@pytest.fixture(scope="module")
def built(out_dir) -> dict[str, FixtureFile]:
    return {
        case_id: build(name, out_dir, **params)
        for case_id, (name, params) in zip(IDS, GOOD_CASES, strict=True)
    }


@pytest.mark.parametrize(("name", "params"), GOOD_CASES, ids=IDS)
def test_builds_a_valid_closed_solid(name, params):
    spec = catalog()[name]
    part = spec.builder(**_resolve_params(spec, params))
    assert o.is_valid(part.shape)
    assert o.free_edges(part.shape) == []
    assert o.non_manifold_edges(part.shape) == []
    assert o.faces_outside_solids(part.shape) == []
    assert all(o.volume(s) > 0 for s in o.solids(part.shape))


@pytest.mark.parametrize("case_id", IDS)
def test_volume_matches_closed_form(built, case_id):
    f = built[case_id]
    assert f.volume_exact is not None
    assert abs(f.volume - f.volume_exact) <= VOLUME_RTOL * f.volume_exact


@pytest.mark.parametrize("case_id", IDS)
def test_round_trip_keeps_names_unit_and_size(built, case_id):
    f = built[case_id]
    rb = read_step(f.step_path)
    s = rb.unit_scale_to_m
    assert rb.file_unit == "mm" and s == pytest.approx(1e-3, rel=1e-15)
    assert o.is_valid(rb.shape)
    assert len(o.solids(rb.shape)) == f.body_count
    assert len(o.faces(rb.shape)) == f.face_count
    assert abs(o.volume(rb.shape) * s**3 - f.volume) <= VOLUME_RTOL * f.volume
    assert max(abs(a * s - b) for a, b in zip(o.bbox(rb.shape), f.bbox, strict=True)) <= BBOX_ATOL
    assert rb.unnamed_faces() == []  # every face of a good part carries a name

    got = rb.face_names()
    assert set(got) == set(f.face_names)
    for name, facts in f.named_faces.items():
        found = [(a * s * s, tuple(x * s for x in c)) for a, c in map(o.area_and_centroid, got[name])]
        assert len(found) == facts.count, name
        for expected in facts.faces:  # pair each face by nearest centroid, then compare area too
            best = min(
                found,
                key=lambda g, e=expected: max(abs(p - q) for p, q in zip(g[1], e.centroid, strict=True)),
            )
            found.remove(best)
            assert (
                max(abs(p - q) for p, q in zip(best[1], expected.centroid, strict=True)) <= CENTROID_ATOL
            ), name
            assert best[0] == pytest.approx(expected.area, rel=AREA_RTOL), name

    bodies = rb.body_names()
    assert set(bodies) == set(f.body_names)
    for name, facts in f.bodies.items():
        (solid,) = bodies[name]
        assert o.volume(solid) * s**3 == pytest.approx(facts.volume, rel=VOLUME_RTOL)
        centroid = [x * s for x in o.volume_centroid(solid)]
        assert max(abs(p - q) for p, q in zip(centroid, facts.centroid, strict=True)) <= CENTROID_ATOL


def test_named_faces_are_where_a_study_expects_them(built):
    bar = built["cantilever_bar"]
    assert bar.named_faces["fixed"].centroid == pytest.approx((0.0, 0.0, 0.0), abs=1e-12)
    assert bar.named_faces["load"].centroid == pytest.approx((0.1, 0.0, 0.0), abs=1e-12)
    assert bar.named_faces["load"].area == pytest.approx(1e-4, rel=1e-12)
    bracket = built["l_bracket"]
    for hole, y in (("hole_1", -0.01), ("hole_2", 0.01)):
        h = bracket.named_faces[hole]
        assert h.count == 1 and h.faces[0].surface_type == "cylinder"
        assert h.centroid == pytest.approx((0.035, y, 0.0025), abs=1e-12)
        assert h.area == pytest.approx(3.141592653589793 * 0.008 * 0.005, rel=1e-9)
    assert bracket.named_faces["fillet"].faces[0].surface_type == "cylinder"
    assert built["stepped_shaft"].named_faces["fillet"].faces[0].surface_type == "torus"
    assert built["ribbed_plate"].named_faces["top"].count == 4  # three ribs split the top into four strips
    asm = built["two_plate_assembly"]
    assert asm.body_count == 2
    assert asm.named_faces["contact_1"].centroid[2] == pytest.approx(asm.named_faces["contact_2"].centroid[2])
    for case, dz in (("two_plate_assembly-gap=0.5", 5e-4), ("two_plate_assembly-gap=-0.5", -5e-4)):
        faces = built[case].named_faces
        assert faces["contact_2"].centroid[2] - faces["contact_1"].centroid[2] == pytest.approx(dz)
    assert "hole_2" not in built["l_bracket-n_holes=1"].face_names
    assert "fillet" not in built["l_bracket-fillet_radius=0.0"].face_names
    quarter = built["plate_with_hole-symmetry=quarter"]
    assert {"sym_x", "sym_y", "hole", "load"} <= set(quarter.face_names)
    assert quarter.volume == pytest.approx(built["plate_with_hole"].volume / 4, rel=1e-12)
