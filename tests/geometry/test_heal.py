"""Healing: explicit, on a copy, and every change reported with the faces involved and how far geometry moved."""

from __future__ import annotations

import pytest

pytest.importorskip("OCP")

import test_importer_parts as parts  # noqa: E402
from OCP.BRepAlgoAPI import BRepAlgoAPI_Cut  # noqa: E402
from OCP.BRepCheck import BRepCheck_Analyzer  # noqa: E402
from OCP.BRepPrimAPI import BRepPrimAPI_MakeCylinder, BRepPrimAPI_MakeSphere  # noqa: E402
from OCP.gp import gp_Ax2, gp_Dir, gp_Pnt  # noqa: E402
from OCP.TopAbs import TopAbs_FACE, TopAbs_SHELL, TopAbs_SOLID  # noqa: E402
from pydantic import ValidationError  # noqa: E402

from fea.core.geometry import HealingRecord  # noqa: E402
from fea.geometry import heal, importer  # noqa: E402
from fea.geometry.gate import GateOptions, area_of, items, run_gate, volume_of  # noqa: E402
from fea.geometry.heal import HealOptions, heal_shape, heal_shape_detailed  # noqa: E402

MM = 1e-3
INLINE = GateOptions(isolation="inline")


def count(shape, kind) -> int:
    return importer.shape_map(shape, kind).Extent()


def operations(records: list[HealingRecord]) -> list[str]:
    return [r.operation for r in records]


def valid(shape) -> bool:
    return bool(BRepCheck_Analyzer(shape, True).IsValid())


@pytest.fixture(scope="module")
def files(tmp_path_factory):
    d = tmp_path_factory.mktemp("heal")
    box = parts.write_step(parts.box(), d / "box.step", product_name="Block", face_names=parts.BOX_FACE_NAMES)
    return {
        "box": box,
        "flip": parts.flip_face_in_step(box, d / "flip.step", "x_max"),
        "bound": parts.flip_bound_in_step(box, d / "bound.step", "x_max"),
        "shaft": parts.write_step(parts.stepped_shaft(), d / "shaft.step"),
    }


@pytest.mark.parametrize("build", [parts.box, parts.filleted_bracket, parts.plate_with_hole, parts.stepped_shaft, parts.two_boxes])
def test_good_shape_comes_back_untouched(build):
    shape = build()
    healed, records = heal_shape(shape)
    assert healed is shape  # the very same object: nothing was rebuilt
    assert records == []
    result = heal_shape_detailed(shape)
    assert not result.changed and result.within_tolerance and result.max_deviation_m == 0.0
    n = count(shape, TopAbs_FACE)
    assert result.face_map == {i: [i] for i in range(1, n + 1)}


def test_input_is_never_modified():
    shape = parts.open_box()
    healed, records = heal_shape(shape)
    assert records and healed is not shape
    assert count(shape, TopAbs_SOLID) == 1 and not valid(shape)  # the input is still the broken solid
    assert count(healed, TopAbs_SOLID) == 0


def test_inside_out_body_is_turned():
    shape = parts.inverted_box()
    result = heal_shape_detailed(shape)
    records = result.records()
    assert operations(records) == ["turn_body"]
    r = records[0]
    assert r.max_deviation == 0.0 and r.within_tolerance and r.where == [1, 2, 3, 4, 5, 6]
    assert "inside out" in r.message
    solid = items(importer.shape_map(result.shape, TopAbs_SOLID))[0]
    assert volume_of(solid) == pytest.approx(100.0 * 50.0 * 20.0, rel=1e-12)
    assert result.body_map == {1: [1]}
    assert run_gate(result.shape, MM, options=INLINE).passed


def test_open_solid_is_demoted_and_said_so():
    result = heal_shape_detailed(parts.open_box())
    records = result.records()
    assert operations(records) == ["drop_solid"]
    assert records[0].where == [1, 2, 3, 4, 5] and "open shell" in records[0].message
    assert result.body_map == {1: []}
    assert result.before["valid"] is False and result.after["valid"] is True
    assert not run_gate(result.shape, MM, options=INLINE).passed  # healing cannot invent the missing face


def test_flipped_face_is_flipped_back_and_names_follow(files):
    data = importer.read_step(files["flip"])
    assert not valid(data.shape)
    result = heal_shape_detailed(data.shape)
    records = result.records()
    assert operations(records) == ["flip_face", "renumber_faces"]
    assert all(r.within_tolerance and r.max_deviation == 0.0 for r in records)
    assert valid(result.shape) and run_gate(result.shape, MM, options=INLINE).passed
    # the face that was flipped is named in both numberings
    assert result.records("input")[0].where == [2]
    new_id = result.face_map[2][0]
    assert records[0].where == [new_id]
    names = heal.remap_names(data.face_names, result.face_map)
    assert names[new_id] == "x_max"
    assert sorted(names.values()) == sorted(parts.BOX_FACE_NAMES.values())
    # OpenCascade's default read ends up with the same faces under the same names
    assert names == importer.read_step_default(files["flip"]).face_names


def test_strict_read_of_a_flipped_face_reports_a_reversed_boundary(files):
    strict = importer.read_step(files["flip"], repairs="none")
    result = heal_shape_detailed(strict.shape)
    records = result.records()
    assert operations(records) == ["reverse_boundary", "renumber_faces"]
    assert records[0].max_deviation == pytest.approx(0.0, abs=1e-12) and records[0].within_tolerance
    assert valid(result.shape)
    areas = [area_of(f) for f in items(importer.shape_map(result.shape, TopAbs_FACE))]
    assert min(areas) > 0.0


def test_sewing_is_only_done_when_asked():
    shape = parts.gapped_box(gap=2e-4)
    untouched, records = heal_shape(shape)
    assert untouched is shape and records == []

    result = heal_shape_detailed(shape, HealOptions(sew=True))
    assert count(result.shape, TopAbs_SOLID) == 1 and count(result.shape, TopAbs_SHELL) == 1
    ops = operations(result.records())
    assert ops[0] == "sew" and "make_solid" in ops and "raise_tolerance" in ops
    assert result.within_tolerance
    assert 1e-7 < result.max_deviation_m <= 1e-6  # a 0.2 um gap was closed
    assert run_gate(result.shape, MM, options=INLINE).passed
    sew = result.records()[0]
    assert sew.where == [1, 2, 3, 4, 5, 6] and "free edges went from 24 to 0" in sew.message


def test_change_beyond_tolerance_is_flagged_and_measured():
    shape = parts.gapped_box(gap=5e-3)  # 5 um, above the default allowed 1 um
    result = heal_shape_detailed(shape, HealOptions(sew=True))
    assert result.changed and not result.within_tolerance
    beyond = [r for r in result.records() if not r.within_tolerance]
    assert {r.operation for r in beyond} == {"sew", "raise_tolerance"}
    for r in beyond:
        assert r.max_deviation == pytest.approx(5.25e-6, rel=0.02)  # the gap, in metres
        assert r.where  # the faces are named
    assert result.max_deviation_m == pytest.approx(5.25e-6, rel=0.02)

    allowed = heal_shape_detailed(shape, HealOptions(sew=True, allowed_deviation=1e-4))
    assert allowed.within_tolerance

    too_far = heal_shape_detailed(parts.gapped_box(gap=5e-2), HealOptions(sew=True))  # 50 um: beyond the sewing reach
    assert count(too_far.shape, TopAbs_SOLID) == 0


def test_unit_scale_converts_the_reported_distance():
    shape = parts.gapped_box(gap=5e-3)
    mm = heal_shape_detailed(shape, HealOptions(sew=True, sew_tolerance=1e-5))
    inch = heal_shape_detailed(shape, HealOptions(sew=True, unit_scale_to_m=0.0254, sew_tolerance=1e-5 * 25.4))
    assert inch.max_deviation_m == pytest.approx(mm.max_deviation_m * 25.4, rel=1e-6)


def test_non_manifold_body_is_split_and_that_needs_approval():
    result = heal_shape_detailed(parts.non_manifold_solid())
    records = result.records()
    split = records[0]
    assert split.operation == "split_body" and not split.within_tolerance and split.max_deviation is None
    assert "2 bodies" in split.message and split.where == list(range(1, 13))
    assert result.body_map == {1: [1, 2]}
    assert not result.within_tolerance and result.max_deviation_m is None
    assert heal.remap_names({1: "cubes"}, result.body_map) == {1: "cubes", 2: "cubes"}


def test_closed_shell_without_a_solid_becomes_a_body():
    result = heal_shape_detailed(parts.non_manifold_shape())
    ops = operations(result.records())
    assert "make_solid" in ops and "regroup_shells" in ops
    assert count(result.shape, TopAbs_SOLID) == 2
    kept = heal_shape_detailed(parts.non_manifold_shape(), HealOptions(make_solids=False))
    assert count(kept.shape, TopAbs_SOLID) == 0


def test_healing_does_not_remove_small_features():
    """ShapeFix rebuilds these faces without changing them: nothing is reported and the gate still fails."""
    for build in (parts.tiny_edge_part, parts.sliver_face_part, parts.self_intersecting_solid):
        shape = build()
        healed, records = heal_shape(shape)
        assert healed is shape and records == []


def test_fix_shape_can_be_switched_off():
    shape = parts.inverted_box()
    healed, records = heal_shape(shape, HealOptions(fix_shape=False))
    assert healed is shape and records == []


def test_reader_repair_record(files):
    data = importer.read_step(files["bound"])
    records = heal.reader_repair_records(data.strict_shape, data.shape, data.repaired_faces, HealOptions())
    assert len(records) == 1
    r = records[0]
    assert r.operation == "reader_boundary_direction" and r.where == [2]
    assert r.max_deviation == pytest.approx(0.0, abs=1e-12) and r.within_tolerance
    assert "boundary loop" in r.message

    shaft = importer.read_step(files["shaft"])
    r = heal.reader_repair_records(shaft.strict_shape, shaft.shape, shaft.repaired_faces)[0]
    assert r.where == shaft.repaired_faces and r.max_deviation < 1e-12 and r.within_tolerance
    assert heal.reader_repair_records(shaft.strict_shape, shaft.shape, []) == []


def test_records_are_plain_and_complete(files):
    data = importer.read_step(files["flip"])
    _, records = heal_shape(data.shape)
    for r in records:
        assert isinstance(r, HealingRecord)
        assert r.operation and r.message.endswith(".")
        assert r.max_deviation is not None and r.where
        assert HealingRecord.model_validate(r.model_dump()) == r


def test_within_allowed_rule():
    assert heal.within_allowed(0.0, 1e-6) and heal.within_allowed(1e-6, 1e-6)
    assert heal.within_allowed(1e-6 * (1 + 1e-9), 1e-6)  # rounding does not tip it over
    assert not heal.within_allowed(1.1e-6, 1e-6)
    assert not heal.within_allowed(None, 1e-6)  # a change with no measurable size always needs approval


def test_remap_names():
    assert heal.remap_names({1: "a", 2: "b", 3: "c"}, {1: [2], 2: [1, 4], 3: []}) == {1: "b", 2: "a", 4: "b"}


def test_options_reject_unknown_names():
    with pytest.raises(ValidationError):
        HealOptions(tolerance=1e-3)  # type: ignore[call-arg]
    assert HealOptions().sew is False and HealOptions().approved_beyond_tolerance is False


def test_a_seam_put_into_a_face_is_not_a_movement():
    """The reader may add the seam a closed surface is cut along; the outline and the surface decide what moved."""
    ball = BRepPrimAPI_MakeSphere(20.0).Shape()
    drill = BRepPrimAPI_MakeCylinder(gp_Ax2(gp_Pnt(0.0, 0.0, -50.0), gp_Dir(0.0, 0.0, 1.0)), 5.0, 100.0).Shape()
    whole = items(importer.shape_map(ball, TopAbs_FACE))
    cut = items(importer.shape_map(BRepAlgoAPI_Cut(ball, drill).Shape(), TopAbs_FACE))
    assert importer.outline_edges(whole[0]) == []  # a whole ball has no outline, only a seam and two poles
    assert sorted(len(importer.outline_edges(f)) for f in cut) == [2, 2]  # the two rims, for the ball and for the bore
    assert heal._boundary_deviation(whole[0], whole[0], HealOptions()) == pytest.approx(0.0, abs=1e-12)
    assert heal._boundary_deviation(cut[0], cut[0], HealOptions()) == pytest.approx(0.0, abs=1e-12)
    assert heal._boundary_deviation(whole[0], cut[0], HealOptions()) is None  # an outline came or went: not measurable


def test_records_say_that_healing_was_applied():
    _, records = heal_shape(parts.inverted_box())
    assert records and all(r.applied for r in records)
