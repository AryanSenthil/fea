"""Measurement 5 seed: fixture names agree with geometric rules through the engine's own importer and selectors."""

from __future__ import annotations

import pytest

pytest.importorskip("OCP")
importer = pytest.importorskip("fea.geometry.importer")
inspect = pytest.importorskip("fea.geometry.inspect")
select = pytest.importorskip("fea.geometry.select")

from fea.core.errors import SelectionError  # noqa: E402
from fea.core.geometry import (  # noqa: E402
    FacesByCylinder,
    FacesByExtreme,
    FacesByName,
    GateReport,
    GeometryModel,
)
from fea.geometry.fixtures import build, catalog, variants  # noqa: E402


def _model(fixture) -> GeometryModel:
    data = importer.read_step(fixture.step_path)  # raw read, no ShapeFix
    bodies, faces = inspect.describe_shape(data.shape, data.unit_scale_to_m, data.face_names, data.body_names)
    lo = [min(f.bbox[k] for f in faces) for k in range(3)]
    hi = [max(f.bbox[k + 3] for f in faces) for k in range(3)]
    return GeometryModel(
        id=fixture.name,
        name=fixture.name,
        source_path=str(fixture.step_path),
        source_sha256="",
        length_unit=data.length_unit,
        unit_scale_to_m=data.unit_scale_to_m,
        bodies=bodies,
        faces=faces,
        gate=GateReport(passed=True, checks=[]),
        brep_path="",
        bbox=(*lo, *hi),
    )


def _ids(model, selector) -> set[int]:
    return set(select.resolve_faces(model, selector))


def _bracket_rules(model, hole_d: float) -> None:
    holes = _ids(model, FacesByCylinder(radius=hole_d / 2, holes_only=True))
    assert holes == _ids(model, FacesByName(names=["hole_1", "hole_2"]))
    assert _ids(model, FacesByExtreme(direction=(0, 0, 1))) == _ids(model, FacesByName(names=["load"]))


def test_bracket_thickness_and_moved_hole_variants_agree(tmp_path):
    spec = catalog()["l_bracket"]
    files = variants("l_bracket", spec.thickness_param, [3.0, 4.0, 5.0, 6.0, 8.0], tmp_path)
    files += variants("l_bracket", "hole_x", [45.0], tmp_path)
    for f in files:
        _bracket_rules(_model(f), f.params["hole_diameter"] * 1e-3)


def test_removed_hole_leaves_its_name_unresolvable(tmp_path):
    model = _model(build("l_bracket", tmp_path, n_holes=1))
    assert len(_ids(model, FacesByCylinder(radius=0.004, holes_only=True))) == 1
    with pytest.raises(SelectionError):
        select.resolve_faces(model, FacesByName(names=["hole_2"]))


@pytest.mark.parametrize(
    ("name", "rule", "names"),
    [
        ("thin_wall_box", FacesByExtreme(direction=(0, 0, 1)), ["rim"]),
        ("thin_wall_box", FacesByExtreme(direction=(0, 0, -1)), ["bottom"]),
        ("ribbed_plate", FacesByExtreme(direction=(0, 0, -1)), ["bottom"]),
        ("cantilever_bar", FacesByExtreme(direction=(1, 0, 0)), ["load"]),
        ("plate_with_hole", FacesByCylinder(radius=0.010, holes_only=True), ["hole"]),
    ],
)
def test_names_agree_with_rules(tmp_path, name, rule, names):
    model = _model(build(name, tmp_path))
    assert _ids(model, rule) == _ids(model, FacesByName(names=names))
