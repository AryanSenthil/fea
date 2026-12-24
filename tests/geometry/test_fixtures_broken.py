"""Broken test parts really carry their defect, before and after a STEP round trip."""

from __future__ import annotations

import importlib.util

import pytest

pytest.importorskip("OCP")

from OCP.BRepAlgoAPI import BRepAlgoAPI_Check  # noqa: E402

from fea.geometry.fixtures import _occ as o  # noqa: E402
from fea.geometry.fixtures import build, catalog, read_step  # noqa: E402
from fea.geometry.fixtures.catalog import _resolve_params  # noqa: E402

BROKEN = [name for name, s in catalog().items() if s.kind == "broken"]
HAS_IMPORTER = importlib.util.find_spec("fea.geometry.importer") is not None


def _built(name, **params):
    spec = catalog()[name]
    return spec.builder(**_resolve_params(spec, params))


def _min_edge(shape) -> float:
    return min(o.edge_length(e) for e in o.edges(shape))


def _strip_width(face) -> float:
    area, _ = o.area_and_centroid(face)
    return 2 * area / o.perimeter(face)


def _bop_valid(shape) -> bool:
    return bool(BRepAlgoAPI_Check(shape).IsValid())


@pytest.fixture(scope="module")
def written(tmp_path_factory):
    out = tmp_path_factory.mktemp("broken_parts")
    return {name: build(name, out) for name in BROKEN}


def test_every_broken_part_names_its_fault():
    assert len(BROKEN) == 9
    for name in BROKEN:
        fault = catalog()[name].fault
        assert fault is not None and fault.codes and fault.check, name


def test_open_shell(written):
    part = _built("open_shell")
    assert len(o.free_edges(part.shape)) == 4 and not o.is_valid(part.shape)
    rb = read_step(written["open_shell"].step_path)
    assert len(o.free_edges(rb.shape)) == 4  # OCCT's default read turns the "solid" into a shell
    assert "load" not in rb.face_names() and "fixed" in rb.face_names()
    assert written["open_shell"].volume_exact is None


def test_two_bodies_unexpected(written):
    f = written["two_bodies_unexpected"]
    assert f.body_count == 2 and f.fault_measured["expected_body_count"] == 1
    rb = read_step(f.step_path)
    assert len(o.solids(rb.shape)) == 2
    assert len(rb.body_names()["bar"]) == 2  # both lumps carry the one body name


def test_sliver_face(written):
    f = written["sliver_face"]
    step = f.params["step"]
    assert f.fault_measured["sliver_width"] == pytest.approx(step, rel=1e-3)
    rb = read_step(f.step_path)
    (sliver,) = rb.face_names()["sliver"]
    assert _strip_width(sliver) == pytest.approx(step, rel=1e-3)  # mm, as read
    assert o.is_valid(rb.shape)  # a valid solid: only a small-feature check finds it


def test_tiny_edge(written):
    f = written["tiny_edge"]
    part = _built("tiny_edge")
    assert _min_edge(part.shape) == pytest.approx(1e-6, rel=1e-6)
    assert o.is_valid(part.shape) and o.free_edges(part.shape) == []
    rb = read_step(f.step_path)
    assert _min_edge(rb.shape) == pytest.approx(1e-6, rel=1e-6)  # mm
    assert len(o.faces(rb.shape)) == 6  # a tiny edge, but no tiny face


def test_self_intersecting(written):
    part = _built("self_intersecting")
    assert not o.is_valid(part.shape) and not _bop_valid(part.shape)
    rb = read_step(written["self_intersecting"].step_path)
    # OCCT's default read splits the crossing faces so BRepCheck passes; the boolean checker still fails it
    assert not _bop_valid(rb.shape)


def test_inch_units(written):
    f = written["inch_units"]
    bar = build("cantilever_bar", f.step_path.parent)
    assert f.length_unit == "inch" and f.unit_scale_to_m == 0.0254
    rb = read_step(f.step_path)
    assert rb.file_unit == "inch"
    s = rb.unit_scale_to_m
    assert max(abs(a * s - b) for a, b in zip(o.bbox(rb.shape), bar.bbox, strict=True)) <= 1e-9
    assert o.volume(rb.shape) * s**3 == pytest.approx(bar.volume, rel=1e-9)
    assert f.volume == pytest.approx(bar.volume, rel=1e-9)


def test_wrong_scale(written):
    f = written["wrong_scale"]
    bar = build("cantilever_bar", f.step_path.parent)
    rb = read_step(f.step_path)
    assert rb.file_unit == "mm"
    length_read = (o.bbox(rb.shape)[3] - o.bbox(rb.shape)[0]) * rb.unit_scale_to_m
    assert length_read == pytest.approx(0.1e-3, rel=1e-12)
    assert (bar.bbox[3] - bar.bbox[0]) / length_read == pytest.approx(1000.0, rel=1e-12)
    assert f.volume == pytest.approx(bar.volume * 1e-9, rel=1e-9)


def test_zero_thickness_wall(written):
    part = _built("zero_thickness_wall")
    assert len(o.faces_outside_solids(part.shape)) == 1
    assert len(o.non_manifold_edges(part.shape)) == 3  # the sheet shares three edges with the box
    rb = read_step(written["zero_thickness_wall"].step_path)
    (wall,) = rb.face_names()["zero_wall"]
    loose = o.faces_outside_solids(rb.shape)
    assert len(loose) == 1 and loose[0].IsSame(wall)
    assert len(o.free_edges(rb.shape)) == 4  # STEP stores the sheet apart, so all its edges come back free


def test_non_manifold_edge(written):
    part = _built("non_manifold_edge")
    assert len(o.solids(part.shape)) == 1 and len(o.non_manifold_edges(part.shape)) == 1
    rb = read_step(written["non_manifold_edge"].step_path)
    assert len(o.non_manifold_edges(rb.shape)) == 1


@pytest.mark.skipif(not HAS_IMPORTER, reason="fea.geometry.importer not built yet")
def test_raw_import_keeps_every_defect(written):
    """The engine's raw reader (no ShapeFix) sees each defect as written."""
    importer = pytest.importorskip("fea.geometry.importer")
    raw = {name: importer.read_step(written[name].step_path) for name in BROKEN}
    assert not o.is_valid(raw["open_shell"].shape) and len(o.free_edges(raw["open_shell"].shape)) == 4
    assert len(o.solids(raw["open_shell"].shape)) == 1  # the file claims a solid
    assert len(o.solids(raw["two_bodies_unexpected"].shape)) == 2
    assert _min_edge(raw["sliver_face"].shape) == pytest.approx(1e-3, rel=1e-6)
    assert _min_edge(raw["tiny_edge"].shape) == pytest.approx(1e-6, rel=1e-6)
    assert not o.is_valid(raw["self_intersecting"].shape)
    assert raw["inch_units"].length_unit == "inch"
    assert raw["inch_units"].unit_scale_to_m == pytest.approx(0.0254, rel=1e-12)
    assert len(o.faces_outside_solids(raw["zero_thickness_wall"].shape)) == 1
    nm = raw["non_manifold_edge"].shape
    assert len(o.solids(nm)) == 1 and len(o.non_manifold_edges(nm)) == 1 and not o.is_valid(nm)
