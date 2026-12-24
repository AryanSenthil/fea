"""write_step: names survive STEPCAFControl_Reader, units are written as asked, bad input is refused."""

from __future__ import annotations

import pytest

pytest.importorskip("OCP")

from OCP.Interface import Interface_Static  # noqa: E402
from OCP.STEPCAFControl import STEPCAFControl_Controller  # noqa: E402

from fea.core.errors import GeometryError, InputError, UnitError  # noqa: E402
from fea.geometry.fixtures import _occ as o  # noqa: E402
from fea.geometry.fixtures import read_step, write_step  # noqa: E402


def _box_named():
    box = o.box(0, 0, 0, 10, 20, 30)
    names = {
        "bottom": o.one(o.planes(box, (0, 0, -1), 0.0), "bottom"),
        "top": o.one(o.planes(box, (0, 0, 1), 30.0), "top"),
        "sides": o.planes(box, (1, 0, 0)) + o.planes(box, (-1, 0, 0)),
    }
    return box, names


def test_face_and_body_names_round_trip(tmp_path):
    box, names = _box_named()
    path = write_step(box, tmp_path / "box.step", face_names=names, body_names={"block": box})
    assert path.is_file() and path.is_absolute()
    rb = read_step(path)
    got = rb.face_names()
    assert set(got) == {"bottom", "top", "sides"}
    assert len(got["sides"]) == 2 and len(rb.unnamed_faces()) == 2
    _, c_top = o.area_and_centroid(got["top"][0])
    assert c_top == pytest.approx((5.0, 10.0, 30.0), abs=1e-12)
    assert [s.ShapeType() for s in rb.body_names()["block"]] == [o.solids(box)[0].ShapeType()]
    assert rb.product_names == ["block"]  # a lone body names the product
    text = path.read_text()
    assert "ADVANCED_FACE('top'" in text and "MANIFOLD_SOLID_BREP('block'" in text
    assert "AP242_MANAGED_MODEL_BASED_3D_ENGINEERING_MIM_LF" in text


def test_two_bodies_keep_their_names(tmp_path):
    a, b = o.box(0, 0, 0, 1, 1, 1), o.box(0, 0, 1, 1, 1, 2)
    path = write_step(o.compound([a, b]), tmp_path / "two.step", body_names={"lower": a, "upper": b})
    rb = read_step(path)
    bodies = rb.body_names()
    assert set(bodies) == {"lower", "upper"}
    assert o.volume_centroid(bodies["upper"][0])[2] == pytest.approx(1.5, abs=1e-12)
    assert rb.product_names == ["two"]


def test_prism_far_cap_keeps_its_name(tmp_path):
    """OCCT's writer drops the name of a face carrying its own location; write_step bakes locations first."""
    prism = o.prism(o.polygon_face([(0, 0, 0), (4, 0, 0), (4, 3, 0)]), (0, 0, 5))
    near = o.one(o.planes(prism, (0, 0, -1), 0.0), "near")
    far = o.one(o.planes(prism, (0, 0, 1), 5.0), "far")
    assert near.IsPartner(far) and not far.Location().IsIdentity()  # the trap is really there
    rb = read_step(write_step(prism, tmp_path / "prism.step", face_names={"near": near, "far": far}))
    assert set(rb.face_names()) == {"near", "far"}
    assert o.area_and_centroid(rb.face_names()["far"][0])[1][2] == pytest.approx(5.0)


@pytest.mark.parametrize(("unit", "metres"), [("mm", 1e-3), ("m", 1.0), ("cm", 1e-2), ("inch", 0.0254)])
def test_unit_is_written_unscaled(tmp_path, unit, metres):
    box = o.box(0, 0, 0, 2, 3, 4)
    rb = read_step(write_step(box, tmp_path / f"u_{unit}.step", unit=unit))
    assert rb.file_unit == unit
    size = [
        (hi - lo) * rb.unit_scale_to_m
        for lo, hi in zip(o.bbox(rb.shape)[:3], o.bbox(rb.shape)[3:], strict=True)
    ]
    assert size == pytest.approx([2 * metres, 3 * metres, 4 * metres], rel=1e-12)


def test_writer_settings_are_restored(tmp_path):
    STEPCAFControl_Controller.Init_s()
    before = {k: Interface_Static.CVal_s(k) for k in ("write.step.unit", "write.stepcaf.subshapes.name")}
    write_step(o.box(0, 0, 0, 1, 1, 1), tmp_path / "x.step", unit="inch")
    assert {k: Interface_Static.CVal_s(k) for k in before} == before


def test_bad_input_is_refused(tmp_path):
    box, names = _box_named()
    other = o.box(5, 5, 5, 6, 6, 6)
    with pytest.raises(UnitError):
        write_step(box, tmp_path / "a.step", unit="furlong")
    with pytest.raises(GeometryError, match="not part of the shape"):
        write_step(box, tmp_path / "b.step", face_names={"stray": o.faces(other)[0]})
    with pytest.raises(InputError, match="two names"):
        write_step(box, tmp_path / "c.step", face_names={"top": names["top"], "also_top": names["top"]})
    with pytest.raises(InputError):
        write_step(box, tmp_path / "d.step", face_names={"": names["top"]})
    with pytest.raises(InputError):
        write_step("not a shape", tmp_path / "e.step")


def test_build123d_shapes_are_accepted(tmp_path):
    bd = pytest.importorskip("build123d")
    part = bd.Box(10, 20, 30)
    top = part.faces().sort_by(bd.Axis.Z)[-1]
    rb = read_step(write_step(part, tmp_path / "b3d.step", face_names={"top": top}, body_names={"box": part}))
    assert set(rb.face_names()) == {"top"} and set(rb.body_names()) == {"box"}
    assert o.area_and_centroid(rb.face_names()["top"][0])[1][2] == pytest.approx(15.0)


def test_build123d_export_step_drops_face_names(tmp_path):
    """The finding behind write_step: build123d 0.14's own exporter writes no face labels."""
    bd = pytest.importorskip("build123d")
    part = bd.Box(10, 20, 30)
    for i, face in enumerate(part.faces()):
        face.label = f"face_{i}"
    part.label = "box"
    path = tmp_path / "b3d_native.step"
    bd.export_step(part, str(path))
    rb = read_step(path)
    assert rb.face_names() == {}
    assert "face_0" not in path.read_text()
