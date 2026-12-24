"""What an import took for granted is in the first line of its answer; what to compare with the CAD system is in every answer."""

from __future__ import annotations

import importlib.util
import re
import sys
from pathlib import Path

import pytest
from stored_results import checked

import fea.commands._geometryio as geometryio
import fea.commands.geometry  # noqa: F401 - registers the commands
from fea.core.errors import InputError
from fea.engine.registry import LocalContext, call

MM3 = 1e-9


def _parts():
    """The part builders of the geometry tests."""
    pytest.importorskip("OCP")
    name = "geometry_part_builders"
    if name not in sys.modules:
        spec = importlib.util.spec_from_file_location(name, Path(__file__).parents[1] / "geometry" / "test_importer_parts.py")
        sys.modules[name] = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(sys.modules[name])
    return sys.modules[name]


def _go(ws, name, /, **args):
    return checked(call(name, args, LocalContext(ws)))


@pytest.fixture(scope="module")
def files(tmp_path_factory):
    parts, d = _parts(), tmp_path_factory.mktemp("assumed")
    box = parts.write_step(parts.box(), d / "box.step", product_name="Block", face_names=parts.BOX_FACE_NAMES)
    ball = parts.write_step(parts.eighth_ball(), d / "ball.step", product_name="ball")
    no_unit = d / "no_unit.step"  # the same block; only the list of units no longer names one for lengths
    text = box.read_text()
    lengths = re.findall(r"(#\d+) = \( LENGTH_UNIT\(\)", text)
    text, n = re.subn(rf"(GLOBAL_UNIT_ASSIGNED_CONTEXT\s*\(\()({'|'.join(lengths)}),", r"\1", text)
    assert n
    no_unit.write_text(text)
    broken = parts.write_step(parts.open_box(), d / "open.step", product_name="open")
    return {
        "box": box, "inch": parts.write_step(parts.box(), d / "inch.step", unit="INCH", product_name="Block"), "no_unit": no_unit, "open": broken,
        "flip": parts.flip_face_in_step(box, d / "flip.step", "x_max"), "ball": ball, "damaged": parts.flip_edge_in_step(ball, d / "damaged.step", 2),
        "plate": parts.write_step(parts.perforated_plate(12, 10), d / "plate.step", product_name="plate"),
    }  # fmt: skip


# ----------------------------------------------------------------------------------------- the CAD system
def test_every_import_gives_size_volume_and_mass_to_hold_against_the_cad_system(files, workspace):
    out = _go(workspace, "geometry.import", path=str(files["box"]))
    assert out.volume == pytest.approx(1e-4, rel=1e-6)  # 100 x 50 x 20 mm
    assert (out.size_text, out.volume_text, out.mass_text) == ("100 x 50 x 20 mm", "100 cm^3", "100 g for each 1 g/cm^3 of density")
    assert out.compare_with_cad == ("Compare with the CAD system before anything is computed: size 100 x 50 x 20 mm, volume 100 cm^3, mass 100 g for each 1 g/cm^3 "
                                    "of density. A difference means a wrong unit or a damaged file.")
    assert _go(workspace, "geometry.info", geometry_id=out.geometry_id).compare_with_cad == out.compare_with_cad

    inch = _go(workspace, "geometry.import", path=str(files["inch"]))
    assert inch.volume_text == "6.1024 in^3 (100 cm^3)" and inch.mass_text == "6.1024 lb for each 1 lb/in^3, or 100 g for each 1 g/cm^3 of density"
    assert "3.937 x 1.9685 x 0.7874 inch" in inch.compare_with_cad

    failed = _go(workspace, "geometry.import", path=str(files["open"]))
    assert not failed.may_simulate and "the volume and the mass can be wrong" in failed.compare_with_cad


@pytest.mark.parametrize(("volume", "text", "mass"), [
    (2.5, "2.5 m^3", "2500 kg"), (0.0412, "41200 cm^3", "41.2 kg"), (4.1234e-5, "41.234 cm^3", "41.234 g"), (8e-9, "8 mm^3", "0.008 g")])
def test_volumes_in_ordinary_units(volume, text, mass, files, workspace):
    model = geometryio.open_geometry(workspace, _go(workspace, "geometry.import", path=str(files["box"])).geometry_id).model
    model = model.model_copy(update={"bodies": [model.bodies[0].model_copy(update={"volume": volume})]})
    assert geometryio.volume_text(model) == text and geometryio.mass_text(model) == f"{mass} for each 1 g/cm^3 of density"
    none = model.model_copy(update={"bodies": []})
    assert geometryio.volume_of_bodies(none) is None and "no closed body" in geometryio.volume_text(none) and "no closed body" in geometryio.mass_text(none)


# -------------------------------------------------------------------------------------------- repairs
def test_a_repair_that_makes_another_part_waits_although_nothing_moves(files, workspace):
    """An eighth of a ball with one flag damaged heals into five eighths, within the allowed movement."""
    asked = _go(workspace, "geometry.import", path=str(files["damaged"]), heal="apply")
    h = asked.healing
    assert not asked.may_simulate and h.state == "proposed" and h.needs_owner_approval and h.check_would_pass
    assert all(c.within_tolerance for c in h.changes) and h.volume_after == pytest.approx(5 * _go(workspace, "geometry.import", path=str(files["ball"])).volume, rel=1e-3)
    assert "alter the volume by more than 1%" in h.next_step and "geometry.accept_healing" in h.next_step and "CAD system" in h.next_step
    assert "larger than the allowed movement" not in h.next_step
    names = [c.operation for c in h.changes if not c.applied]
    with pytest.raises(InputError) as refused:
        _go(workspace, "geometry.accept_healing", geometry_id=asked.geometry_id, operations=names, owner_approved=False)
    assert refused.value.code == "approval_required" and "volume goes from" in refused.value.hint

    done = _go(workspace, "geometry.accept_healing", geometry_id=asked.geometry_id, operations=names, owner_approved=True)
    assert done.may_simulate and done.healing.state == "applied" and not done.healing.needs_owner_approval
    assert "healing_beyond_tolerance" in {c.code for c in done.warnings} and "compare the volume with the CAD system" in done.healing.next_step


def test_the_volume_rule_is_the_one_of_the_geometry_package(files, workspace):
    from fea.geometry import heal

    assert geometryio.VOLUME_CHANGE_NEEDS_APPROVAL_REL == heal.VOLUME_CHANGE_NEEDS_APPROVAL_REL == 0.01
    # a proposal stored before the rule holds the two volumes only
    assert not geometryio._volume_kept({"volume_before_m3": 1.0, "volume_after_m3": 1.02}) and geometryio._volume_kept({"volume_before_m3": 1.0, "volume_after_m3": 1.005})
    assert not geometryio._volume_kept({"volume_before_m3": 1.0, "volume_after_m3": None}) and geometryio._volume_kept({"volume_before_m3": None, "volume_after_m3": 1.0})
    report = _go(workspace, "geometry.import", path=str(files["flip"]))  # heal='report' is the default
    assert report.healing.needs_owner_approval and "geometry.accept_healing" in report.healing.next_step


# ------------------------------------------------------------------------------- what was taken for granted
def test_a_file_without_a_unit_says_so_in_the_first_line(files, workspace):
    out = _go(workspace, "geometry.import", path=str(files["no_unit"]))
    assert [c.code for c in out.warnings] == ["unit_not_declared"]
    assert out.verdict.startswith("PASSED, but the file gives no length unit and was read as mm: check that the part really is 100 x 50 x 20 mm. Tell the owner.")
    for command in ("info", "gate"):
        assert _go(workspace, f"geometry.{command}", geometry_id=out.geometry_id).verdict == out.verdict
    assert any("no length unit" in n for n in _go(workspace, "geometry.faces", geometry_id=out.geometry_id).notes)
    plain = _go(workspace, "geometry.import", path=str(files["box"]))
    assert plain.verdict.startswith("PASSED: ") and "unit" not in plain.verdict


def test_a_failed_part_without_a_unit_says_both(files, workspace):
    stored = geometryio.open_geometry(workspace, _go(workspace, "geometry.import", path=str(files["no_unit"]), expect_bodies=3).geometry_id)
    verdict = geometryio.verdict_text(stored.model)
    assert verdict.startswith("FAILED: do not mesh or simulate") and "body_count_mismatch" in verdict and "The file gives no length unit and was read as mm" in verdict


def test_a_check_that_ran_out_of_time_says_that_the_part_was_not_fully_checked(files, workspace):
    limits = {"self_intersection_time_limit": 1e-6}
    out = _go(workspace, "geometry.import", path=str(files["plate"]), limits=limits, owner_approved_limits=True)
    assert out.may_simulate and "self_intersection_not_checked" in {c.code for c in out.warnings}
    assert out.verdict.startswith("PASSED, but only against limits looser than the default")
    assert "The part was not fully checked: the search for surfaces that cross themselves did not finish (" in out.verdict and "time limit" in out.verdict
    # the same with nothing but the default limits: a stored record in which the check ran out of its 60 s
    model = geometryio.open_geometry(workspace, out.geometry_id).model
    assert geometryio.verdict_text(model).startswith("PASSED, but the part was not fully checked: the search for surfaces that cross themselves did not finish")
