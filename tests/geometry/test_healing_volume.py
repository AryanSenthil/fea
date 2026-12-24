"""A repair that changes the volume by more than 1 % waits for the owner, also when no surface moved."""

from __future__ import annotations

import json

import pytest

pytest.importorskip("OCP")

import test_importer_parts as parts  # noqa: E402

from fea.core.errors import GateFailure  # noqa: E402
from fea.geometry import heal, store  # noqa: E402
from fea.geometry.gate import GateOptions  # noqa: E402
from fea.geometry.heal import HealOptions, heal_shape_detailed, volume_changed  # noqa: E402

INLINE = GateOptions(isolation="inline")
APPROVED = HealOptions(approved_beyond_tolerance=True)
EIGHTH = parts.sphere_volume(50.0) / 8


@pytest.fixture(scope="module")
def files(tmp_path_factory):
    d = tmp_path_factory.mktemp("volume")
    ball = parts.write_step(parts.eighth_ball(), d / "ball.step", product_name="ball")
    pair = parts.compound(parts.box(200.0, 200.0, 100.0), parts.translated(parts.box(20.0, 10.0, 10.0), 300.0, 0.0, 0.0))
    pair = parts.write_step(pair, d / "pair.step", product_name="pair", face_names={8: "small"})
    return {"good": ball, "damaged": parts.flip_edge_in_step(ball, d / "damaged.step", 2),
            "pair": parts.flip_face_in_step(pair, d / "pair_flip.step", "small")}


def codes(model) -> set[str]:
    return {c.code for c in model.gate.checks if not c.passed}


def check(model, code: str):
    (found,) = [c for c in model.gate.checks if c.code == code]
    return found


def test_the_limit_is_one_percent_with_the_sign_of_the_volume():
    assert heal.VOLUME_CHANGE_NEEDS_APPROVAL_REL == 0.01
    assert not volume_changed(1.0, 1.0099) and volume_changed(1.0, 1.0101) and volume_changed(1.0, 0.98)
    assert volume_changed(-1.0, 1.0)  # turned inside out: the same size, another sign
    assert volume_changed(1.0, None) and volume_changed(0.0, 1.0)
    assert not volume_changed(None, 1.0)  # nothing to compare with


def test_a_repair_that_moves_nothing_but_makes_another_part_waits(files, workspace):
    """An eighth of a ball with one flag of the file damaged: the repair gives five eighths, moves no surface, and passes every other check."""
    asked = store.import_step(files["damaged"], workspace, heal="apply", gate_options=INLINE)
    assert not asked.gate.passed and "healing_needs_approval" in codes(asked)
    assert asked.healing and all(h.within_tolerance and not h.applied for h in asked.healing if h.operation.startswith(store.PROPOSED_PREFIX))
    stop = check(asked, "healing_needs_approval")
    assert stop.severity == "fail" and stop.details["volume_within_limit"] is False and stop.details["would_pass"] is True
    assert stop.details["volume_after_m3"] == pytest.approx(5 * EIGHTH * 1e-9, rel=1e-3)
    assert "volume changes by more than 1%" in stop.message and "volume goes from" in stop.message and "more than the allowed" not in stop.message
    with pytest.raises(GateFailure):
        store.require_gate(asked)

    report = store.import_step(files["damaged"], workspace, heal="report", gate_options=INLINE)
    assert "needs the owner's approval" in check(report, "healing").message and check(report, "healing").details["volume_within_limit"] is False

    done = store.import_step(files["damaged"], workspace, heal="apply", gate_options=INLINE, heal_options=APPROVED)
    kept = check(done, "healing_beyond_tolerance")  # the approval stays visible for good
    assert done.gate.passed and kept.severity == "warn" and not kept.passed and kept.where and "volume changes by more than 1%" in kept.message
    assert len({asked.id, report.id, done.id}) == 3


def test_a_small_body_of_a_large_part_counts_on_its_own(files, workspace):
    """One face of a 2 cm^3 block beside a 4000 cm^3 block is inside out: the total hardly changes, that body does."""
    asked = store.import_step(files["pair"], workspace, heal="apply", gate_options=INLINE)
    stop = check(asked, "healing_needs_approval")
    before, after = stop.details["volume_before_m3"], stop.details["volume_after_m3"]
    assert abs(after - before) < 0.01 * before and stop.details["volume_within_limit"] is False
    assert "volume of body 2 changes by more than 1%" in stop.message
    log = json.loads((workspace.geometry_dir(asked.id) / "import.json").read_text())
    assert log["healing"]["volume_within_limit"] is False and log["healing"]["within_tolerance"] is True


def test_sewn_faces_have_no_volume_to_compare_with_and_say_so():
    result = heal_shape_detailed(parts.gapped_box(gap=2e-4), HealOptions(sew=True))
    assert result.within_tolerance and result.volume_within_limit and not result.needs_approval
    assert "can only be compared with the CAD system" in store._volume_text(result)


def test_an_import_with_repairs_from_before_the_rule_is_not_reused(files):
    """Only heal='apply' gets another id: geometries and meshes made in the other modes stay valid."""
    sha = store.file_sha256(files["damaged"])
    from fea.core.workspace import content_id

    def old_id(mode):
        options = {"version": store.IMPORT_VERSION, "expect_bodies": None, "heal": mode, "gate": INLINE.model_dump(mode="json"),
                   "heal_options": None if mode == "never" else HealOptions().model_dump(mode="json", exclude={"unit_scale_to_m"})}
        return content_id(store.GEOMETRY_ID_PREFIX, sha, options)

    for mode in ("never", "report", "apply"):
        assert (store.geometry_id(sha, heal=mode, gate_options=INLINE) == old_id(mode)) == (mode != "apply")
