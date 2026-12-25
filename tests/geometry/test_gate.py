"""The geometry gate: good parts pass, each broken part fails with its own code, every limit is an option."""

from __future__ import annotations

import json
import re
import tempfile

import pytest
import test_importer_parts as parts
from OCP.BRepCheck import BRepCheck_Analyzer
from OCP.TopAbs import TopAbs_FACE, TopAbs_SOLID
from OCP.TopoDS import TopoDS_Shape
from pydantic import ValidationError

from fea.core.errors import InputError
from fea.core.geometry import GateCheck, GateReport
from fea.geometry import gate, importer
from fea.geometry.gate import GateOptions, run_gate
from fea.geometry.heal import HealOptions, heal_shape

MM = 1e-3
INLINE = GateOptions(isolation="inline")

GOOD = {
    "box": parts.box,
    "cylinder": parts.cylinder,
    "plate_with_hole": parts.plate_with_hole,
    "filleted_bracket": parts.filleted_bracket,
    "stepped_shaft": parts.stepped_shaft,
    "quarter_plate_with_hole": parts.quarter_plate_with_hole,
    "two_boxes": parts.two_boxes,
    "touching_boxes": parts.touching_boxes,
}

# part -> the codes of severity "fail" that must be exactly the ones that did not pass
BROKEN = {
    "open_solid": (lambda: parts.open_box(as_solid=True), {"invalid_shape", "not_closed", "free_edge"}),
    "open_shell": (lambda: parts.open_box(as_solid=False), {"no_solid", "not_closed", "free_edge"}),
    "overlapping_boxes": (parts.overlapping_boxes, {"overlapping_bodies"}),
    "tiny_edge": (parts.tiny_edge_part, {"tiny_edge", "sliver_face"}),
    "sliver_face": (parts.sliver_face_part, {"sliver_face"}),
    "self_intersecting": (parts.self_intersecting_solid, {"self_intersection"}),
    "non_manifold_shell": (parts.non_manifold_shape, {"no_solid", "non_manifold_edge"}),
    "non_manifold_solid": (parts.non_manifold_solid, {"invalid_shape", "non_manifold_edge"}),
    "inverted": (parts.inverted_box, {"non_positive_volume"}),
    "unsewn_faces": (parts.gapped_box, {"no_solid", "free_edge"}),
    "loose_face": (parts.box_with_loose_face, {"loose_faces", "free_edge"}),
}


def failed(report: GateReport, severity: str = "fail") -> set[str]:
    return {c.code for c in report.checks if not c.passed and c.severity == severity}


def check(report: GateReport, code: str) -> GateCheck:
    found = [c for c in report.checks if c.code == code]
    assert len(found) == 1, f"{code}: {len(found)} checks"
    return found[0]


@pytest.mark.parametrize("name", sorted(GOOD))
def test_good_parts_pass(name):
    report = run_gate(GOOD[name](), MM, options=INLINE)
    assert report.passed, gate.summarize(report)
    assert failed(report) == set() and failed(report, "warn") == set()


@pytest.mark.parametrize("name", sorted(BROKEN))
def test_each_broken_part_fails_with_its_own_code(name):
    build, codes = BROKEN[name]
    report = run_gate(build(), MM, options=INLINE)
    assert not report.passed
    assert failed(report) == codes, gate.summarize(report)


def test_report_lists_every_check_once_with_stable_codes():
    report = run_gate(parts.box(), MM, options=INLINE)
    codes = [c.code for c in report.checks]
    assert len(codes) == len(set(codes))
    expected = {
        "no_solid", "body_count_mismatch", "loose_faces", "invalid_shape", "not_closed", "free_edge", "non_manifold_edge",
        "non_positive_volume", "self_intersection", "overlapping_bodies", "tolerance_too_large", "tolerance_large",
        "tiny_edge", "small_edge", "sliver_face", "narrow_face", "scale_suspect", "unit_not_mm", "surface_mesh",
        "face_area_mismatch",
    }  # fmt: skip
    assert set(codes) == expected
    assert all(c.message for c in report.checks)
    assert report.passed == gate.report_passes(report.checks)


def test_body_count_against_expectation():
    two = parts.two_boxes()
    assert run_gate(two, MM, expect_bodies=2, options=INLINE).passed
    report = run_gate(two, MM, expect_bodies=1, options=INLINE)
    c = check(report, "body_count_mismatch")
    assert not report.passed and not c.passed and c.severity == "fail"
    assert c.value == 2 and c.limit == 1
    unasked = check(run_gate(two, MM, options=INLINE), "body_count_mismatch")
    assert unasked.passed and unasked.severity == "info"


def test_findings_name_the_faces():
    shape = parts.open_box()
    n = importer.shape_map(shape, TopAbs_FACE).Extent()
    free = check(run_gate(shape, MM, options=INLINE), "free_edge")
    assert free.where and set(free.where) <= set(range(1, n + 1))
    assert free.value == 4  # the four edges around the missing top

    crossing = check(run_gate(parts.self_intersecting_solid(), MM, options=INLINE), "self_intersection")
    assert crossing.where and all(i >= 1 for i in crossing.where)

    loose = check(run_gate(parts.box_with_loose_face(), MM, options=INLINE), "loose_faces")
    assert loose.where == [7]

    tiny = check(run_gate(parts.tiny_edge_part(), MM, options=INLINE), "tiny_edge")
    assert tiny.where and tiny.value == pytest.approx(1e-9, rel=1e-6)  # 1e-6 mm, in metres
    assert tiny.limit is not None and tiny.value < tiny.limit


def test_faces_outside_every_solid_fail_the_gate():
    """A face that belongs to no body must stop the import (describe_shape gives it body 0)."""
    report = run_gate(parts.box_with_loose_face(), MM, options=INLINE)
    assert not report.passed and "loose_faces" in failed(report)
    relaxed = run_gate(parts.box_with_loose_face(), MM, options=GateOptions(isolation="inline", loose_faces_severity="warn"))
    assert "loose_faces" in failed(relaxed, "warn")


def test_seam_on_a_boundary_edge_is_not_non_manifold():
    report = run_gate(parts.quarter_plate_with_hole(), MM, options=INLINE)
    assert check(report, "non_manifold_edge").passed and check(report, "free_edge").passed


def test_overlap_and_touching():
    over = check(run_gate(parts.overlapping_boxes(), MM, options=INLINE), "overlapping_bodies")
    assert not over.passed
    assert over.value == pytest.approx(20 * 30 * 35 * 1e-9, rel=1e-6)  # shared volume in m^3
    assert check(run_gate(parts.touching_boxes(), MM, options=INLINE), "overlapping_bodies").passed
    off = run_gate(parts.overlapping_boxes(), MM, options=GateOptions(isolation="inline", check_overlap=False))
    assert off.passed and check(off, "overlap_not_checked").severity == "info"


def test_self_intersection_can_be_switched_off():
    report = run_gate(parts.self_intersecting_solid(), MM, options=GateOptions(isolation="inline", check_self_intersection=False))
    assert report.passed
    assert check(report, "self_intersection_not_checked").severity == "info"


def test_every_limit_is_an_option():
    # tiny edge: 1e-6 mm on a part about 114 mm across
    tiny = parts.tiny_edge_part()
    loose = GateOptions(isolation="inline", tiny_edge_rel=1e-12, small_edge_rel=1e-12, sliver_face_rel=1e-12, narrow_face_rel=1e-12)
    assert run_gate(tiny, MM, options=loose).passed
    # the same good block fails when the limits are made absurdly strict
    strict = GateOptions(isolation="inline", tiny_edge_rel=0.5)
    assert "tiny_edge" in failed(run_gate(parts.box(), MM, options=strict))
    strict = GateOptions(isolation="inline", sliver_face_rel=0.5)
    assert "sliver_face" in failed(run_gate(parts.box(), MM, options=strict))
    strict = GateOptions(isolation="inline", min_volume_rel=10.0)
    assert "non_positive_volume" in failed(run_gate(parts.box(), MM, options=strict))


def test_two_levels_for_small_features():
    step = parts.tiny_edge_part(step=0.05)  # 0.05 mm on about 114 mm: below 1e-3, above 1e-5 of the size
    report = run_gate(step, MM, options=INLINE)
    assert report.passed
    assert failed(report, "warn") >= {"small_edge", "narrow_face"}


def test_size_after_unit_conversion():
    box = parts.box()
    assert check(run_gate(box, 1e-6, options=INLINE), "scale_suspect").passed is False  # 0.11 mm across
    assert check(run_gate(box, 1.0, options=INLINE), "scale_suspect").passed is False  # 114 m across
    ok = check(run_gate(box, MM, options=INLINE), "scale_suspect")
    assert ok.passed and ok.value == pytest.approx(0.11357816691600547, rel=1e-9)
    wide = GateOptions(isolation="inline", min_size_m=1e-6, max_size_m=1e4, expected_unit_scale_to_m=None)
    assert run_gate(box, 1e-6, options=wide).passed and run_gate(box, 1.0, options=wide).passed


def test_unit_other_than_expected_is_a_warning():
    report = run_gate(parts.box(), 0.0254, options=INLINE)
    c = check(report, "unit_not_mm")
    assert report.passed and not c.passed and c.severity == "warn"
    assert "inch" in c.message
    assert check(run_gate(parts.box(), MM, options=INLINE), "unit_not_mm").passed
    any_unit = GateOptions(isolation="inline", expected_unit_scale_to_m=None)
    assert check(run_gate(parts.box(), 0.0254, options=any_unit), "unit_not_mm").passed


def test_large_tolerances():
    box = parts.box()  # about 114 mm across
    coarse = run_gate(parts.with_tolerance(box, 1.0), MM, options=INLINE)  # 1 mm
    c = check(coarse, "tolerance_too_large")
    assert not coarse.passed and not c.passed
    assert c.value == pytest.approx(1e-3, rel=1e-9) and c.where
    middling = run_gate(parts.with_tolerance(box, 0.01), MM, options=INLINE)  # 10 um: a warning only
    assert middling.passed and failed(middling, "warn") == {"tolerance_large"}
    relaxed = GateOptions(isolation="inline", tolerance_fail_rel=0.5, tolerance_warn_rel=0.5, tolerance_warn_abs_m=1.0)
    assert run_gate(parts.with_tolerance(box, 1.0), MM, options=relaxed).passed


def test_surface_mesh_check():
    assert check(run_gate(parts.box(), MM, options=INLINE), "surface_mesh").passed
    open_part = check(run_gate(parts.open_box(), MM, options=INLINE), "surface_mesh")
    assert not open_part.passed and open_part.severity == "warn"
    off = run_gate(parts.box(), MM, options=GateOptions(isolation="inline", check_tessellation=False))
    assert check(off, "surface_mesh_not_checked").severity == "info"


def test_a_face_whose_triangles_miss_its_area_fails_the_gate():
    """One wrong edge direction in the file, healed: BRepCheck then calls a solid valid whose volume is 43 % short."""
    fixtures = _catalogue()
    with tempfile.TemporaryDirectory() as tmp:
        built = fixtures.build("domed_pin", tmp)
        text = built.step_path.read_text()
        verdicts = []
        for m in re.finditer(r"ORIENTED_EDGE\([^;]*?\.([TF])\.\);", text, re.S):
            path = built.step_path.with_name("turned.step")
            path.write_text(text[: m.start(1)] + ("F" if m[1] == "T" else "T") + text[m.end(1) :])
            shape = heal_shape(importer.read_step(path).shape)[0]
            volume = sum(gate.volume_of(s) for s in gate.items(importer.shape_map(shape, TopAbs_SOLID)))
            report = run_gate(shape, MM, options=INLINE)
            right = volume * 1e-9 == pytest.approx(built.volume_exact, rel=1e-6)
            verdicts.append((right, report.passed, failed(report), bool(BRepCheck_Analyzer(shape).IsValid())))
    wrong = [v for v in verdicts if not v[0]]
    assert any(valid for *_, valid in wrong)  # the case exists: valid for BRepCheck, wrong volume
    assert not any(passed for _, passed, _, _ in wrong)
    assert any(codes == {"face_area_mismatch"} for _, _, codes, _ in wrong)  # and only this check sees it


def test_checks_carry_their_figures_as_data():
    """``details`` holds what the message says in words, so nobody has to read numbers out of a sentence."""

    def details(shape, code, **options):
        report = run_gate(shape, MM, options=GateOptions(isolation="inline", **options))
        for c in report.checks:
            json.dumps(c.details, allow_nan=False)  # JSON-safe
        return check(report, code).details

    assert details(parts.box(), "no_solid") == {"solids": 1, "shells": 1, "faces": 6, "edges": 12, "vertices": 8}
    assert details(parts.box_with_loose_face(), "loose_faces") == {"loose_faces": 1, "faces": 7}
    assert details(parts.two_boxes(), "body_count_mismatch") == {"bodies": 2, "expected": None}
    assert details(parts.box(), "scale_suspect")["box_size_m"] == pytest.approx([0.1, 0.05, 0.02], rel=1e-6)
    volumes = details(parts.two_boxes(), "non_positive_volume")
    assert volumes["n_bodies"] == 2 and [v["body"] for v in volumes["bodies"]] == [1, 2] and all(v["volume_m3"] > 0 for v in volumes["bodies"])
    free = details(parts.open_box(), "free_edge")
    assert free["free_edges"] == 4 and free["edges"] == 12
    assert details(parts.open_box(), "not_closed") == {"shells": 1, "open_shells": [{"shell": 1, "free_edges": 4}]}
    shared = details(parts.non_manifold_solid(), "non_manifold_edge")["non_manifold_edges"]
    assert [e["uses"] for e in shared] == [4] and len(shared[0]["faces"]) == 4
    with tempfile.TemporaryDirectory() as tmp:  # read without any repair, the dome's boundary is open at the pole
        strict = importer.read_step(_catalogue().build("domed_pin", tmp).step_path, repairs="none").shape
    (dome,) = details(strict, "invalid_shape")["sub_shapes"]
    assert dome["kind"] == "face" and len(dome["faces"]) == 1 and any("NotClosed" in s for s in dome["statuses"])
    (pair,) = details(parts.overlapping_boxes(), "overlapping_bodies")["pairs"]
    assert pair["bodies"] == [1, 2] and pair["shared_volume_m3"] == pytest.approx(20 * 30 * 35 * 1e-9, rel=1e-6)
    tiny = details(parts.tiny_edge_part(), "tiny_edge")
    assert tiny["count"] >= 1 and tiny["smallest"][0]["value_m"] == pytest.approx(1e-9, rel=1e-6) and tiny["smallest"][0]["faces"]
    assert details(parts.with_tolerance(parts.box(), 1.0), "tolerance_too_large")["largest_m"]["vertices"] == pytest.approx(1e-3)
    assert details(parts.self_intersecting_solid(), "self_intersection")["n_findings"] >= 1
    assert details(parts.open_box(), "surface_mesh")["open_bodies"] == [1]


def test_null_shape_fails():
    report = run_gate(TopoDS_Shape(), MM, options=INLINE)
    assert not report.passed and failed(report) == {"no_solid"}


def test_gate_does_not_change_the_shape():
    shape = parts.open_box()
    before = importer.shape_map(shape, TopAbs_FACE).Extent()
    first = run_gate(shape, MM, options=INLINE)
    second = run_gate(shape, MM, options=INLINE)
    assert importer.shape_map(shape, TopAbs_FACE).Extent() == before
    assert [c.model_dump() for c in first.checks] == [c.model_dump() for c in second.checks]


def test_options_reject_unknown_names():
    with pytest.raises(ValidationError):
        GateOptions(tiny_edge=1e-3)  # type: ignore[call-arg]
    for bad in (float("nan"), float("inf")):  # a limit nothing can exceed would let every part pass
        with pytest.raises(ValidationError):
            GateOptions(tolerance_fail_rel=bad)
        with pytest.raises(ValidationError):
            HealOptions(unit_scale_to_m=bad)
        with pytest.raises(InputError, match="unit_scale_to_m"):
            run_gate(parts.box(), bad, options=INLINE)
    assert GateOptions().model_dump() == GateOptions.model_validate(GateOptions().model_dump()).model_dump()


def test_helpers():
    report = run_gate(parts.open_box(), MM, options=INLINE)
    assert {c.code for c in gate.failed_checks(report)} == {"invalid_shape", "not_closed", "free_edge"}
    text = gate.summarize(report)
    assert "FAILED" in text and "not_closed" in text
    assert gate.summarize(run_gate(parts.box(), MM, options=INLINE)).startswith("geometry gate passed")


def test_helper_process_gives_the_same_verdicts_and_enforces_the_time_limit():
    """The heavy checks run in a helper process so that a time limit can stop them."""
    worker = GateOptions(isolation="worker")
    for build, codes in (BROKEN["self_intersecting"], BROKEN["overlapping_boxes"]):
        assert failed(run_gate(build(), MM, options=worker)) == codes
    assert run_gate(parts.filleted_bracket(), MM, options=worker).passed

    plate = parts.perforated_plate()  # 486 faces: the self-intersection check takes seconds
    limited = GateOptions(isolation="worker", self_intersection_time_limit_s=0.2)
    report = run_gate(plate, MM, options=limited)
    stopped = check(report, "self_intersection_not_checked")
    assert not stopped.passed and stopped.severity == "warn" and "time limit" in stopped.message
    assert report.passed  # an unfinished check warns by default; it does not fail the part
    strict = limited.model_copy(update={"unchecked_severity": "fail"})
    assert not run_gate(plate, MM, options=strict).passed
    # the helper is started again for the next call
    assert failed(run_gate(parts.self_intersecting_solid(), MM, options=worker)) == {"self_intersection"}


# ----------------------------------------------------------------------------- the test-part catalogue
def _catalogue():
    from fea.geometry import fixtures
    return fixtures


def test_whole_catalogue(tmp_path):
    fixtures = _catalogue()
    seen = {}
    for name, spec in fixtures.catalog().items():
        built = fixtures.build(name, tmp_path)
        data = importer.read_step(built.step_path)
        expect = 1 if spec.fault and "body_count_mismatch" in spec.fault.codes else None
        report = run_gate(data.shape, data.unit_scale_to_m, expect_bodies=expect, options=INLINE)
        not_passed = {c.code: c.severity for c in report.checks if not c.passed}
        seen[name] = not_passed
        if spec.kind == "good":
            assert report.passed, f"{name}: {gate.summarize(report)}"
            assert not_passed == {}, f"{name}: {not_passed}"
            assert data.unit_scale_to_m == pytest.approx(built.unit_scale_to_m)
            continue
        wanted = set(spec.fault.codes)  # the catalogue names each fault by the gate's own code
        assert wanted <= set(not_passed), f"{name}: wanted {wanted}, got {not_passed}"
        if spec.fault.severity == "fail":
            assert not report.passed, name
            assert all(not_passed[code] == "fail" for code in wanted), f"{name}: {not_passed}"
        else:
            assert report.passed, f"{name}: {gate.summarize(report)}"
            assert all(not_passed[code] == "warn" for code in wanted), f"{name}: {not_passed}"
    assert len(seen) >= 21


def test_the_default_limits_are_the_ones_the_owner_was_told():
    """The values of research/synthesis/working-assumptions.md, section on the CAD import; a change here has to be told there."""
    o = GateOptions()
    assert (o.min_size_m, o.max_size_m, o.expected_unit_scale_to_m) == (1e-3, 50.0, 1e-3)
    assert (o.tiny_edge_rel, o.sliver_face_rel, o.tolerance_fail_rel) == (1e-5, 1e-5, 1e-3)  # these fail
    assert (o.small_edge_rel, o.narrow_face_rel, o.tolerance_warn_rel, o.tolerance_warn_abs_m) == (1e-3, 1e-3, 1e-5, 1e-6)  # these warn
    assert (o.face_area_mismatch_rel, o.overlap_volume_rel, o.min_volume_rel, o.loose_faces_severity) == (0.3, 1e-6, 1e-12, "fail")
    assert (o.self_intersection_time_limit_s, o.overlap_time_limit_s, o.worker_start_time_limit_s) == (60.0, 60.0, 120.0)
    assert o.unchecked_severity == "warn"
