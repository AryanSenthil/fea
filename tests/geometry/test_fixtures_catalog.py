"""Catalogue, parameters, variants for measurement 5, determinism, sidecars and build time."""

from __future__ import annotations

import json
import time

import pytest

pytest.importorskip("OCP")

from fea.core.errors import InputError, NotFoundError  # noqa: E402
from fea.geometry.fixtures import FixtureFile, build, catalog, file_stem, read_step, variants  # noqa: E402

GOOD = {
    "cantilever_bar",
    "l_bracket",
    "thin_wall_box",
    "ribbed_plate",
    "plate_with_hole",
    "thick_cylinder",
    "stepped_shaft",
    "heat_sink",
    "two_plate_assembly",
    "slender_column",
    "ball_cut",
    "domed_pin",
}
BROKEN = {
    "open_shell",
    "two_bodies_unexpected",
    "sliver_face",
    "tiny_edge",
    "self_intersecting",
    "inch_units",
    "wrong_scale",
    "zero_thickness_wall",
    "non_manifold_edge",
}
CATALOGUE_BUILD_LIMIT_S = 30.0  # generous: about 1 s on the build machine


def test_catalogue_lists_every_part():
    cat = catalog()
    assert {n for n, s in cat.items() if s.kind == "good"} == GOOD
    assert {n for n, s in cat.items() if s.kind == "broken"} == BROKEN
    for name, spec in cat.items():
        if spec.kind == "good":
            assert spec.thickness_param in spec.defaults, name
            assert spec.fault is None
    assert cat["l_bracket"].moved_feature_param == "hole_x"


def test_bad_names_and_parameters_are_refused(tmp_path):
    with pytest.raises(NotFoundError):
        build("no_such_part", tmp_path)
    with pytest.raises(InputError, match="no parameter"):
        build("cantilever_bar", tmp_path, lenght=50.0)
    with pytest.raises(InputError, match="fillet"):
        build("l_bracket", tmp_path, hole_x=12.0)  # the hole would cut the fillet
    with pytest.raises(InputError):
        build("cantilever_bar", tmp_path, length=True)
    with pytest.raises(InputError, match="whole number"):
        build("ribbed_plate", tmp_path, rib_count=2.5)
    with pytest.raises(InputError):
        build("ribbed_plate", tmp_path, rib_thickness=0.0)
    with pytest.raises(InputError):
        build("plate_with_hole", tmp_path, symmetry="half")
    with pytest.raises(InputError, match="cut must be one of"):
        build("ball_cut", tmp_path, cut="slice")
    with pytest.raises(InputError, match="longer than its radius"):
        build("domed_pin", tmp_path, length=10.0)


def test_file_stem_names_the_changed_parameters():
    assert file_stem("l_bracket", dict(catalog()["l_bracket"].defaults)) == "l_bracket"
    params = dict(catalog()["l_bracket"].defaults) | {"thickness": 4.0, "hole_x": 45.0}
    assert file_stem("l_bracket", params) == "l_bracket__hole_x-45__thickness-4"


@pytest.mark.parametrize(
    ("name", "values"),
    [
        ("l_bracket", [3.0, 4.0, 5.0, 6.0, 8.0]),
        ("thin_wall_box", [1.0, 1.5, 2.0, 3.0, 4.0]),
        ("ribbed_plate", [3.0, 4.0, 5.0, 6.0, 8.0]),
    ],
)
def test_five_thickness_variants(tmp_path, name, values):
    param = catalog()[name].thickness_param
    files = variants(name, param, values, tmp_path)
    assert len({f.step_path for f in files}) == 5 and all(f.step_path.is_file() for f in files)
    assert [f.params[param] for f in files] == values
    vols = [f.volume for f in files]
    assert vols == sorted(vols) and len(set(vols)) == 5  # more thickness, more material
    assert all(f.face_names == files[0].face_names for f in files)  # same names on every variant
    for f in files:
        assert abs(f.volume - f.volume_exact) <= 1e-9 * f.volume_exact
    rb = read_step(files[-1].step_path)
    assert set(rb.face_names()) == set(files[-1].face_names)


def test_moved_hole_and_removed_hole_variants(tmp_path):
    base, moved = variants("l_bracket", "hole_x", [35.0, 45.0], tmp_path)
    for hole in ("hole_1", "hole_2"):
        dx = moved.named_faces[hole].centroid[0] - base.named_faces[hole].centroid[0]
        assert dx == pytest.approx(0.010, abs=1e-12)
        assert moved.named_faces[hole].area == pytest.approx(base.named_faces[hole].area, rel=1e-12)
    assert moved.volume == pytest.approx(base.volume, rel=1e-12)
    one = build("l_bracket", tmp_path, n_holes=1)
    assert "hole_1" in one.face_names and "hole_2" not in one.face_names
    assert one.face_count == base.face_count - 1


def test_two_builds_are_byte_identical(tmp_path):
    for name in sorted(GOOD | BROKEN):
        a = build(name, tmp_path / "a")
        b = build(name, tmp_path / "b")
        assert a.step_path.read_bytes() == b.step_path.read_bytes(), name
        assert a.sidecar_path.read_bytes() == b.sidecar_path.read_bytes(), name


def test_sidecar_holds_the_facts(tmp_path):
    f = build("l_bracket", tmp_path, thickness=4.0)
    data = json.loads(f.sidecar_path.read_text(encoding="utf-8"))
    assert data["step_path"] == f.step_path.name and data["sidecar_path"] == f.sidecar_path.name
    again = FixtureFile.model_validate(data | {"step_path": f.step_path, "sidecar_path": f.sidecar_path})
    assert again == f
    assert data["params"]["thickness"] == 4.0 and data["length_unit"] == "mm"
    assert data["named_faces"]["hole_1"]["count"] == 1


def test_whole_catalogue_builds_quickly(tmp_path):
    start = time.perf_counter()
    files = [build(name, tmp_path) for name in catalog()]
    elapsed = time.perf_counter() - start
    assert len(files) == len(GOOD | BROKEN) == 21
    assert elapsed < CATALOGUE_BUILD_LIMIT_S, f"catalogue took {elapsed:.1f} s"
