"""The reading commands repeat what the stored confidence card said about the peak it graded, name the settings the run
did not use, and do not show the cap of the safety factor as a value."""

from __future__ import annotations

import numpy as np
import pytest
from stored_results import S0, checked, static_result

import fea.commands.results  # noqa: F401 - registers the results commands
from fea.commands._resultio import value_text
from fea.core.results import Check, ConfidenceCard
from fea.core.testing import box_mesh
from fea.engine.registry import LocalContext, call
from fea.results.derive import SAFETY_FACTOR_CAP
from fea.results.query import card_peak_verdict, with_card_verdict
from fea.results.store import save_result

CARD_SAYS = ("Peak von Mises stress 27.5 MPa on face 2 sits on a suspected singularity (sharp re-entrant edge between faces 1 and 10): "
             "it is not converged and keeps rising as the mesh is refined, so it is not a usable number. Read the stress a short distance away, or add a fillet.")
UNUSED = "The run did not use 1 setting(s) of the study: mesh.size was given and not used: the mesh was made before."


def _peak_check(node: int, singular: bool) -> Check:
    return Check(name="stress_peak", status="fail" if singular else "pass", unit="1", message=CARD_SAYS if singular else "Peak von Mises stress 27.5 MPa is resolved.",
                 details={"peak": 27.5e6, "node": node, "singular": singular, "singular_kind": "geometry" if singular else None})


@pytest.fixture
def bar(workspace):
    """The bar of the shared results in a workspace of its own, and a function that stores it again with a card."""
    mesh = box_mesh((0.2, 0.04, 0.02), (8, 4, 2))
    save_result(workspace, static_result(mesh), mesh, result_id="res_plain", dtype="float64")
    plain = call("results.summary", {"result_id": "res_plain"}, LocalContext(workspace)).summary["von_mises_max"]

    def stored(result_id: str, singular: bool, node: int | None = None, checks=()):
        result = static_result(mesh)
        result.checks = [*result.checks, *checks]
        result.confidence = ConfidenceCard(status="fail" if singular else "pass", fidelity="accurate",
                                           checks=[_peak_check(plain["node"] if node is None else node, singular)])
        save_result(workspace, result, mesh, result_id=result_id, dtype="float64")
        return lambda name, **args: checked(call(name, {"result_id": result_id, **args}, LocalContext(workspace)))

    return workspace, plain, stored


def test_the_summary_the_extreme_and_the_top_repeat_the_cards_verdict_on_the_peak_it_graded(bar):
    workspace, plain, stored = bar
    assert plain["singularity"]["likely_singular"] is False  # the screen of the one node finds nothing: what the commands used to say
    run = stored("res_card", True)

    summary = run("results.summary")
    judged = summary.summary["von_mises_max"]["singularity"]
    assert judged["likely_singular"] is True and judged["graded_by_card"] is True and judged["node"] == plain["node"]
    assert judged["reasons"][0]["text"] == f"the confidence card graded this peak: {CARD_SAYS}"
    assert judged["advice"].startswith("Treat this peak as not converged.")
    assert f"the von Mises peak likely sits on a singularity: the confidence card graded this peak: {CARD_SAYS}" in summary.notes

    extreme = run("results.extreme", field="stress.von_mises")
    assert extreme.extreme.node == plain["node"] and extreme.singularity.likely is True
    assert extreme.singularity.reasons == [f"the confidence card graded this peak: {CARD_SAYS}"]

    top = run("results.top", field="stress.von_mises", n=3)
    assert top.spots[0].node == plain["node"] and top.spots[0].likely_singular is True
    assert top.spots[0].reasons == [f"the confidence card graded this peak: {CARD_SAYS}"]
    assert [s.likely_singular for s in top.spots[1:]] == [False, False]  # the card graded one node; the others are screened as before

    # the same result without a card: the screen alone, as before
    alone = call("results.extreme", {"result_id": "res_plain", "field": "stress.von_mises"}, LocalContext(workspace))
    assert alone.singularity.likely is False and "no singularity pattern found" in alone.singularity.advice


def test_a_card_that_graded_another_node_or_agrees_changes_nothing(bar):
    _, plain, stored = bar
    elsewhere = stored("res_elsewhere", True, node=0)("results.summary").summary["von_mises_max"]["singularity"]
    assert elsewhere == plain["singularity"]
    agrees = stored("res_agrees", False)("results.summary").summary["von_mises_max"]["singularity"]
    assert agrees == {**plain["singularity"], "graded_by_card": True}


def test_a_peak_the_card_passed_is_not_called_singular_by_the_screen_of_one_node():
    screen = {"node": 7, "likely_singular": True, "reasons": [{"text": "sharp re-entrant edge between faces 1 and 10", "advice": "Add a fillet."}],
              "advice": "Treat this peak as not converged. Add a fillet.", "limits": "a screen"}
    card = ConfidenceCard(status="pass", fidelity="accurate", checks=[_peak_check(7, False)])
    verdict = card_peak_verdict(card)
    assert verdict == {"node": 7, "likely_singular": False, "status": "pass", "message": "Peak von Mises stress 27.5 MPa is resolved."}
    assert card_peak_verdict(card.model_dump(mode="json")) == verdict and card_peak_verdict(None) is None
    out = with_card_verdict(screen, verdict)
    assert out["likely_singular"] is False and out["reasons"] == [] and out["graded_by_card"] is True
    assert "did not treat it as a singularity" in out["advice"] and "sharp re-entrant edge between faces 1 and 10" in out["advice"]
    assert screen["likely_singular"] is True  # the note handed in is not changed
    # a card whose check has no node (the stress could not be read) gives no verdict
    unusable = ConfidenceCard(status="fail", fidelity="accurate", checks=[Check(name="stress_peak", status="fail", message="x", details={"unusable": "NaN"})])
    assert card_peak_verdict(unusable) is None


def test_the_summary_names_the_settings_the_run_did_not_use(bar):
    _, _, stored = bar
    unused = Check(name="settings_not_used", status="warn", kind="note", message=UNUSED, details={"settings": {"mesh.size": "the mesh was made before"}})
    notes = stored("res_unused", False, checks=[unused])("results.summary").notes
    assert notes.count(UNUSED) == 1
    assert UNUSED not in stored("res_used", False)("results.summary").notes


def test_the_cap_of_the_safety_factor_is_not_shown_as_a_value(workspace):
    """A bar that carries next to nothing: every safety factor is at the cap of 1000."""
    mesh = box_mesh((0.2, 0.04, 0.02), (8, 4, 2))
    result = static_result(mesh)
    for step in result.steps:
        step.node_fields["stress"] = step.node_fields["stress"] * 1e-6
    save_result(workspace, result, mesh, result_id="res_idle", dtype="float64")
    entry = call("results.summary", {"result_id": "res_idle"}, LocalContext(workspace)).summary["safety_factor_min"]
    assert entry["value"] == SAFETY_FACTOR_CAP and entry["capped"] is True and entry["text"] == "above 1000"
    extreme = call("results.extreme", {"result_id": "res_idle", "field": "safety_factor", "kind": "min"}, LocalContext(workspace))
    assert extreme.extreme.value == SAFETY_FACTOR_CAP and extreme.extreme.text == "above 1000"
    assert value_text(SAFETY_FACTOR_CAP, "1", "safety_factor_min") == "above 1000" == value_text(SAFETY_FACTOR_CAP, "1", "safety_factor.tresca")
    assert value_text(999.0, "1", "safety_factor_min") == "999" and value_text(1000.0, "1", "displacement") != "above 1000"
    # a loaded bar keeps its number
    loaded = static_result(mesh)
    save_result(workspace, loaded, mesh, result_id="res_loaded", dtype="float64")
    entry = call("results.summary", {"result_id": "res_loaded"}, LocalContext(workspace)).summary["safety_factor_min"]
    assert entry["value"] == pytest.approx(250e6 / (2.75 * S0), rel=1e-6) and "capped" not in entry and "text" not in entry
    assert np.isfinite(entry["value"])
