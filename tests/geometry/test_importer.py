"""STEP reading: units, names, reader messages, and the raw read against OpenCascade's default read."""

from __future__ import annotations

import math

import pytest

pytest.importorskip("OCP")

import test_importer_parts as parts  # noqa: E402
from OCP.Bnd import Bnd_Box  # noqa: E402
from OCP.BRepBndLib import BRepBndLib  # noqa: E402
from OCP.BRepCheck import BRepCheck_Analyzer  # noqa: E402
from OCP.Interface import Interface_Static  # noqa: E402
from OCP.STEPCAFControl import STEPCAFControl_Controller  # noqa: E402
from OCP.TopAbs import TopAbs_FACE, TopAbs_SOLID  # noqa: E402

from fea.core.errors import GeometryError, NotFoundError  # noqa: E402
from fea.geometry import importer  # noqa: E402
from fea.geometry.gate import area_of, items, volume_of  # noqa: E402

BOX = (100.0, 50.0, 20.0)  # mm


@pytest.fixture(scope="module")
def files(tmp_path_factory):
    """STEP files written once for this module."""
    d = tmp_path_factory.mktemp("importer")
    out = {
        "mm": parts.write_step(parts.box(), d / "box_mm.step", product_name="Block", face_names=parts.BOX_FACE_NAMES),
        "inch": parts.write_step(parts.box(), d / "box_in.step", unit="INCH", product_name="Block", face_names=parts.BOX_FACE_NAMES),
        "two": parts.write_step(
            parts.two_boxes(), d / "two.step", product_name="pair", face_names={1: "a", 7: "b"}, body_names={1: "left", 2: "right"}
        ),
        "shaft": parts.write_step(parts.stepped_shaft(), d / "shaft.step", product_name="shaft"),
    }
    out["flip"] = parts.flip_face_in_step(out["mm"], d / "box_flip.step", "x_max")
    out["bound"] = parts.flip_bound_in_step(out["mm"], d / "box_bound.step", "x_max")
    out["named_solid"] = parts.edit_step(out["mm"], d / "box_named.step", r"MANIFOLD_SOLID_BREP\(''", "MANIFOLD_SOLID_BREP('Block body'")
    out["uncertain"] = parts.set_step_uncertainty(out["mm"], d / "box_unc.step", 0.05)
    return out


def bbox(shape) -> tuple[float, ...]:
    box = Bnd_Box()
    BRepBndLib.AddOptimal_s(shape, box, False, False)
    lo, hi = box.CornerMin(), box.CornerMax()
    return (lo.X(), lo.Y(), lo.Z(), hi.X(), hi.Y(), hi.Z())


def count(shape, kind) -> int:
    return importer.shape_map(shape, kind).Extent()


def test_millimetre_file(files):
    data = importer.read_step(files["mm"])
    assert data.length_unit == "mm"
    assert data.unit_scale_to_m == pytest.approx(1e-3, rel=1e-12)
    assert data.unit_declared and not data.healed_on_read and data.repairs == "none"
    assert count(data.shape, TopAbs_FACE) == 6 and count(data.shape, TopAbs_SOLID) == 1
    assert bbox(data.shape) == pytest.approx((0, 0, 0, *BOX), abs=1e-9)
    assert data.messages == [] and data.fails == []
    assert data.schema is not None and data.read_seconds > 0.0


def test_inch_file_gives_metres(files):
    data = importer.read_step(files["inch"])
    assert data.length_unit == "inch"
    assert data.unit_scale_to_m == pytest.approx(0.0254, rel=1e-12)
    # the shape stays in the file's own unit: a 100 mm block is 3.937 inch long
    assert bbox(data.shape) == pytest.approx((0, 0, 0, *(v / 25.4 for v in BOX)), abs=1e-9)
    in_metres = [v * data.unit_scale_to_m for v in bbox(data.shape)]
    assert in_metres == pytest.approx((0, 0, 0, 0.1, 0.05, 0.02), abs=1e-12)
    solid = items(importer.shape_map(data.shape, TopAbs_SOLID))[0]
    assert volume_of(solid) * data.unit_scale_to_m**3 == pytest.approx(1e-4, rel=1e-9)


def test_unit_label_falls_back_to_the_number():
    assert importer.unit_label(1e-3) == "mm"
    assert importer.unit_label(0.0254) == "inch"
    assert importer.unit_label(1.0) == "m"
    assert "0.0123" in importer.unit_label(0.0123)


@pytest.mark.parametrize("key", ["mm", "inch"])
def test_face_and_body_names_survive(files, key):
    data = importer.read_step(files[key])
    assert data.face_names == parts.BOX_FACE_NAMES
    assert data.body_names == {1: "Block"}


def test_names_of_two_bodies(files):
    data = importer.read_step(files["two"])
    assert count(data.shape, TopAbs_SOLID) == 2 and count(data.shape, TopAbs_FACE) == 12
    assert data.body_names == {1: "left", 2: "right"}
    assert data.face_names == {1: "a", 7: "b"}


def test_single_solid_keeps_its_own_name(files):
    """The reader drops the solid's name when a product holds one solid; the importer puts it back."""
    assert importer.read_step(files["named_solid"]).body_names == {1: "Block body"}
    assert importer.read_step(files["mm"]).body_names == {1: "Block"}  # unnamed solid: the product name


def test_uncertainty_is_reported(files):
    assert importer.read_step(files["mm"]).uncertainty == pytest.approx(1e-7)
    assert importer.read_step(files["uncertain"]).uncertainty == pytest.approx(0.05)


def test_raw_read_keeps_a_flipped_face_and_default_read_hides_it(files):
    strict = importer.read_step(files["flip"], repairs="none")
    assert not BRepCheck_Analyzer(strict.shape, True).IsValid()
    assert strict.face_names == parts.BOX_FACE_NAMES  # faces as written
    assert strict.messages == []
    areas = [area_of(f) for f in items(importer.shape_map(strict.shape, TopAbs_FACE))]
    assert areas[1] == pytest.approx(-1000.0)  # the flipped face reads as the outside of its outline

    default = importer.read_step_default(files["flip"])
    assert default.healed_on_read and default.repairs == "default"
    assert BRepCheck_Analyzer(default.shape, True).IsValid()
    assert any(m.level == "warning" and "orient" in m.text.lower() for m in default.messages)
    assert default.face_names != strict.face_names  # the default read reordered the faces
    assert sorted(default.face_names.values()) == sorted(parts.BOX_FACE_NAMES.values())


def test_default_and_raw_agree_on_a_good_file(files):
    raw, default = importer.read_step(files["mm"]), importer.read_step_default(files["mm"])
    assert raw.face_names == default.face_names and raw.body_names == default.body_names
    a = [area_of(f) for f in items(importer.shape_map(raw.shape, TopAbs_FACE))]
    b = [area_of(f) for f in items(importer.shape_map(default.shape, TopAbs_FACE))]
    assert a == pytest.approx(b, rel=1e-12)


def test_good_file_needs_no_reader_repair(files):
    data = importer.read_step(files["mm"])
    assert data.repairs == "none" and data.repaired_faces == [] and data.strict_shape is None


def test_wrong_loop_direction_is_settled_and_reported(files):
    strict = importer.read_step(files["bound"], repairs="none")
    assert not BRepCheck_Analyzer(strict.shape, True).IsValid()
    data = importer.read_step(files["bound"])
    assert data.repairs == "parametric" and data.repaired_faces == [2]
    assert data.strict_shape is not None
    assert BRepCheck_Analyzer(data.shape, True).IsValid()
    assert any(m.stage == "repair" for m in data.messages)
    assert data.face_names == parts.BOX_FACE_NAMES  # nothing is renumbered
    solid = items(importer.shape_map(data.shape, TopAbs_SOLID))[0]
    assert volume_of(solid) == pytest.approx(BOX[0] * BOX[1] * BOX[2], rel=1e-12)


def test_shaft_needs_only_parameter_space_repairs(files):
    """A correct file whose faces close on themselves reads invalid with every fix off; the repairs move nothing."""
    strict = importer.read_step(files["shaft"], repairs="none")
    assert not BRepCheck_Analyzer(strict.shape, True).IsValid()
    data = importer.read_step(files["shaft"])
    assert data.repairs == "parametric" and data.repaired_faces
    assert BRepCheck_Analyzer(data.shape, True).IsValid()
    solid = items(importer.shape_map(data.shape, TopAbs_SOLID))[0]
    assert volume_of(solid) == pytest.approx(parts.stepped_shaft_volume(), rel=1e-9)
    # and the repaired read is what OpenCascade's own default read gives, face by face
    default = importer.read_step_default(files["shaft"])
    a = [area_of(f) for f in items(importer.shape_map(data.shape, TopAbs_FACE))]
    b = [area_of(f) for f in items(importer.shape_map(default.shape, TopAbs_FACE))]
    assert a == pytest.approx(b, rel=1e-9)


def test_parametric_repairs_do_not_hide_a_flipped_face(files):
    data = importer.read_step(files["flip"])
    assert not BRepCheck_Analyzer(data.shape, True).IsValid()
    assert data.face_names == parts.BOX_FACE_NAMES


def test_reader_settings_are_restored(files):
    STEPCAFControl_Controller.Init_s()
    before = Interface_Static.IVal_s("read.stepcaf.subshapes.name")
    importer.read_step(files["mm"])
    importer.read_step_default(files["mm"])
    assert Interface_Static.IVal_s("read.stepcaf.subshapes.name") == before


def test_two_reads_give_the_same_ids(files):
    a, b = importer.read_step(files["two"]), importer.read_step(files["two"])
    assert a.face_names == b.face_names and a.body_names == b.body_names
    fa = [area_of(f) for f in items(importer.shape_map(a.shape, TopAbs_FACE))]
    fb = [area_of(f) for f in items(importer.shape_map(b.shape, TopAbs_FACE))]
    assert fa == fb


def test_missing_file(tmp_path):
    with pytest.raises(NotFoundError):
        importer.read_step(tmp_path / "nothing.step")


def test_file_that_is_not_step(tmp_path):
    bad = tmp_path / "bad.step"
    bad.write_text("this is not a STEP file\n")
    with pytest.raises(GeometryError) as err:
        importer.read_step(bad)
    assert err.value.code in ("step_unreadable", "step_empty")
    assert err.value.hint


def test_shape_map_ids_are_one_based_and_stable():
    shape = parts.two_boxes()
    faces = importer.shape_map(shape, TopAbs_FACE)
    assert faces.Extent() == 12
    assert faces.FindIndex(faces.FindKey(1)) == 1 and faces.FindIndex(faces.FindKey(12)) == 12
    assert math.isclose(area_of(faces.FindKey(1)), 1600.0)
