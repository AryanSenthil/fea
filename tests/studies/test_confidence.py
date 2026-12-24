"""Confidence card: status rules, headline, text, attach to a result, compare, JSON round trips."""

import json

import pytest

from fea.core.errors import InputError
from fea.core.results import Assumption, Check, ConfidenceCard, Provenance, ResultSet
from fea.studies import gates
from fea.studies.confidence import (
    SCOPE_TEXT,
    CardComparison,
    attach,
    build_card,
    card_from_result,
    card_markdown,
    card_text,
    compare_cards,
    headline,
)
from fea.studies.errorband import (
    calibrated_band,
    convergence_band,
    estimator_bands,
    leaving_out,
    unknown_band,
)
from fea.studies.gates import DEFAULTS


def _passes(n, prefix="gate"):
    """n passing gates plus a fidelity note (so stated bands at accurate fidelity are not flagged)."""
    fid = Check(name="fidelity", status="info", message="Run at the owner's setting with a convergence study.")
    return [fid, *(Check(name=f"{prefix}_{i}", status="pass", message=f"Gate {i} passed.") for i in range(n))]


def test_stated_band_at_accurate_without_convergence_evidence_warns():
    plain = [Check(name="gate", status="pass", message="ok")]
    card = build_card(fidelity="accurate", checks=plain, error_bands={"stress": 0.01})
    fid = next(c for c in card.checks if c.name == "fidelity")
    assert card.status == "warn" and fid.status == "warn" and "no mesh-convergence evidence" in fid.message


def _defaults(n):
    return [Assumption(text=f"Default assumption {i}.", source="default") for i in range(n)]


# ----------------------------------------------------------------------------- status rules
def test_clean_card_passes_and_headline_matches_the_brief():
    card = build_card(fidelity="accurate", checks=_passes(9), error_bands={"stress": 0.05, "displacement": 0.01},
                      owner_assumptions=["a", "b", "c"], assumptions=_defaults(11))
    assert card.status == "pass"
    assert card.error_band == {"stress": 0.05, "displacement": 0.01}
    assert headline(card) == ("Passed 9 of 9 checks at accurate fidelity; stress within about 5 percent, "
                              "displacement within about 1 percent; 3 assumptions are yours, 11 are defaults.")


def test_any_failed_check_fails_the_card():
    checks = [*_passes(5), Check(name="equilibrium", status="fail", message="Loads do not balance.")]
    card = build_card(fidelity="accurate", checks=checks, error_bands={"stress": 0.01})
    assert card.status == "fail"
    assert headline(card).startswith("Failed 1 of 6 checks (force and moment balance) at accurate fidelity")


def test_warnings_downgrade_the_card():
    checks = [*_passes(5), Check(name="mesh_quality", status="warn", message="Poor elements.")]
    card = build_card(fidelity="quick", checks=checks, error_bands={"stress": 0.05})
    assert card.status == "warn"
    assert headline(card).startswith("Passed 5 of 6 checks with 1 warning at quick fidelity")


def test_unknown_band_is_at_best_a_warning():
    card = build_card(fidelity="quick", checks=_passes(4), error_bands=[calibrated_band("stress", None)])
    assert card.status == "warn" and card.error_band == {"stress": None}  # unknown is stated, never dropped
    assert card.error_band_method["stress"] == ("unknown: no calibration data compares quick runs with accurate "
                                                "runs on similar parts, and the engine does not invent a band")
    assert "stress band unknown" in headline(card)
    card = build_card(fidelity="accurate", checks=_passes(4), error_bands={"stress": None})
    assert card.status == "warn" and card.error_band == {"stress": None}


def test_every_result_states_a_band():
    card = build_card(fidelity="accurate", checks=_passes(3))
    assert card.status == "warn" and any(c.name == "error_band.result" for c in card.checks)
    card = build_card(fidelity="accurate", study_type="modal", checks=_passes(3), error_bands={"stress": 0.01})
    names = {c.name for c in card.checks}
    assert "error_band.frequency" in names and card.status == "warn"  # modal must state a frequency band


def test_band_wider_than_target_warns():
    card = build_card(fidelity="accurate", checks=_passes(3), error_bands={"stress": 0.08})
    band = next(c for c in card.checks if c.name == "error_band.stress")
    assert band.status == "warn" and band.limit == DEFAULTS.band_targets["accurate"]["stress"]
    assert build_card(fidelity="quick", checks=_passes(3), error_bands={"stress": 0.08}).status == "pass"


def test_no_gates_is_a_warning():
    card = build_card(fidelity="accurate", error_bands={"stress": 0.01})
    assert card.status == "warn" and any(c.name == "evidence" for c in card.checks)
    assert headline(card).startswith("Passed 0 of 2 checks with 2 warnings")  # evidence + accurate promise


def test_fidelity_check_added_and_accurate_promise_checked():
    card = build_card(fidelity="accurate", study_type="static", checks=_passes(3)[1:],
                      error_bands=estimator_bands(0.01))
    fid = next(c for c in card.checks if c.name == "fidelity")
    assert card.checks[0] is fid or card.checks[0].name == "fidelity"
    assert fid.status == "warn" and "Not run" in fid.message  # static gates missing at accurate
    assert card.status == "warn"
    with pytest.raises(InputError):
        build_card(fidelity="medium", checks=_passes(1))


def test_bands_combined_and_old_band_checks_replaced():
    h = [0.1, 0.2, 0.4]
    gci = convergence_band("stress", [1.0 + 0.5 * x**2 for x in h], h)
    stale = Check(name="error_band.stress", status="pass", message="old")
    card = build_card(fidelity="accurate", checks=[*_passes(2)[1:], stale], error_bands=[gci, *estimator_bands(0.02)])
    stress = [c for c in card.checks if c.name == "error_band.stress"]
    assert len(stress) == 1 and stress[0].message != "old"
    assert card.error_band["stress"] == pytest.approx(max(gci.band, 0.02 / DEFAULTS.estimator_effectivity[0]))
    assert stress[0].kind == "error_band" and stress[0].unit == "1"
    assert card.error_band_method["stress"] == ("3-mesh convergence study plus error estimate on one mesh, an "
                                                "estimate rather than a bound")
    fid = next(c for c in card.checks if c.name == "fidelity")
    assert "3-mesh convergence study" in fid.message


def test_assumptions_grouped_and_deduped():
    card = build_card(fidelity="accurate", checks=_passes(1), error_bands={"stress": 0.01},
                      owner_assumptions=["Bolted joint is rigid.", "Bolted joint is rigid.", " "],
                      assumptions=[Assumption(text="Linear material.", source="default"),
                                   Assumption(text="Mesh refined at holes.", source="engine")])
    texts = [(a.source, a.text) for a in card.assumptions]
    assert texts.count(("owner", "Bolted joint is rigid.")) == 1
    assert card.scope == [SCOPE_TEXT] and all(a.topic != "scope" for a in card.assumptions)
    text = card_text(card)
    assert (text.index("Assumptions, yours") < text.index("Assumptions, defaults")
            < text.index("Assumptions, made by the engine"))
    assert "1 assumption is yours, 1 is a default, 1 was made by the engine" in headline(card)


# ----------------------------------------------------------------------------- text
def test_card_text_layout():
    checks = [*_passes(2), Check(name="mesh_quality", status="warn", message="Poor elements."),
              Check(name="equilibrium", status="fail", message="Loads do not balance.")]
    card = build_card(fidelity="accurate", checks=checks, error_bands={"stress": 0.01})
    text = card_text(card)
    lines = text.splitlines()
    assert lines[0].startswith("Status: FAIL. Failed 1 of 4 checks")
    assert lines[2] == "Most important:" and lines[3] == "1. Loads do not balance."
    assert (text.index("Passed (2)") < text.index("Warnings (1)") < text.index("Failed (1)")
            < text.index("\nError bands:\n"))
    assert SCOPE_TEXT in text


def test_card_markdown_escapes_pipes():
    checks = [Check(name="symmetry", status="pass", message="a | b")]
    md = card_markdown(build_card(fidelity="quick", checks=checks, error_bands={"stress": 0.1}))
    assert "a \\| b" in md and md.startswith("**PASS**")


# ----------------------------------------------------------------------------- attach and round trips
def _result() -> ResultSet:
    return ResultSet(study={"name": "x"}, steps=[], provenance=Provenance(backend="inhouse-cpu"),
                     checks=[Check(name="old", status="pass", message="old")])


def test_attach_and_rebuild():
    card = build_card(fidelity="accurate", checks=_passes(3), error_bands={"stress": 0.02},
                      owner_assumptions=["mine"])
    res = attach(_result(), card)
    assert [c.name for c in res.checks] == [c.name for c in card.checks]
    conf = res.summary["confidence"]
    assert conf["status"] == "pass" and conf["headline"] == headline(card)
    assert conf["checks"] == {"total": 3, "pass": 3, "warn": 0, "fail": 0}
    json.dumps(res.summary)  # JSON-safe
    assert res.confidence == card and res.confidence is not card
    assert conf["error_band_method"] == {"stress": "stated: given with the run"}
    assert card_from_result(res) == card
    res.confidence = None  # a result stored before results kept the card: rebuilt from the summary and checks
    assert card_from_result(res) == card
    with pytest.raises(InputError):
        card_from_result(_result())


def test_card_round_trips_json():
    h = [0.1, 0.2, 0.4]
    card = build_card(fidelity="quick", study_type="static",
                      checks=[*_passes(2), Check(name="mesh_quality", status="warn", message="m", value=0.08, limit=0.1)],
                      error_bands=[convergence_band("stress", [1.0 + 0.5 * x**2 for x in h], h),
                                   calibrated_band("displacement")],
                      owner_assumptions=["mine"])
    again = ConfidenceCard.model_validate_json(card.model_dump_json())
    assert again == card and card_text(again) == card_text(card)


# ----------------------------------------------------------------------------- compare
def test_compare_same_and_different():
    a = build_card(fidelity="accurate", checks=_passes(3), error_bands={"stress": 0.02})
    same = compare_cards(a, a.model_copy(deep=True))
    assert same.same and same.summary == ["The two cards carry the same evidence."]
    b = build_card(fidelity="quick", checks=[*_passes(2), Check(name="gate_2", status="warn", message="w")],
                   error_bands={"stress": 0.12}, owner_assumptions=["only in b"])
    diff = compare_cards(b, a, labels=("quick", "accurate"), values_a={"stress": 2.3e8}, values_b={"stress": 2.5e8})
    assert not diff.same and diff.status == ("warn", "pass") and diff.fidelity == ("quick", "accurate")
    assert [x.quantity for x in diff.bands] == ["stress"]
    assert [x.name for x in diff.checks] == ["gate_2"]
    assert diff.assumptions_only_a == ["only in b"]
    assert diff.coverage == ["quick's stress band (about 12 percent) covers accurate's value (they differ by 8.0 percent)."]
    miss = compare_cards(b, a, labels=("quick", "accurate"), values_a={"stress": 2.0e8}, values_b={"stress": 2.5e8})
    assert "does not cover" in miss.coverage[0]
    assert CardComparison.model_validate_json(diff.model_dump_json()) == diff


# ----------------------------------------------------------------------------- the card's own fields
def test_bands_methods_kinds_and_scope_live_in_the_card_fields():
    h = [0.1, 0.2, 0.4]
    card = build_card(fidelity="accurate", study_type="static", checks=_passes(2)[1:],
                      error_bands=[convergence_band("stress", [1.0 + 0.5 * x**2 for x in h], h)])
    assert set(card.error_band) == {"stress", "displacement"} and card.error_band["displacement"] is None
    assert card.error_band_method == {"stress": "3-mesh convergence study",
                                      "displacement": "unknown: no evidence was given for this quantity"}
    kinds = {c.name: c.kind for c in card.checks}
    assert kinds["error_band.stress"] == kinds["error_band.displacement"] == "error_band"
    assert kinds["fidelity"] == "note" and kinds["gate_0"] == "gate"
    band = next(c for c in card.checks if c.name == "error_band.stress")
    assert band.details["method"] == "gci_three_mesh" and band.details["observed_order"] == pytest.approx(2.0)
    assert card.scope == [SCOPE_TEXT]
    assert card_text(card).splitlines()[-1] == SCOPE_TEXT


def test_scope_assumptions_move_to_scope():
    extra = Assumption(text="The bands do not cover the bolt preload.", source="engine", topic="scope")
    card = build_card(fidelity="quick", checks=_passes(1), error_bands={"stress": 0.1},
                      assumptions=[extra, Assumption(text="Linear material.", source="default")])
    assert card.scope == [SCOPE_TEXT, extra.text] and [a.text for a in card.assumptions] == ["Linear material."]
    assert card_text(card).splitlines()[-2:] == [SCOPE_TEXT, extra.text]
    assert "1 is a default" in headline(card) and "engine" not in headline(card)


def test_hand_built_card_with_an_unknown_band_and_no_band_check_reads_cleanly():
    card = ConfidenceCard(status="warn", fidelity="standard", error_band={"stress": None, "displacement": 0.02},
                          error_band_method={"displacement": "2-mesh convergence study"},
                          checks=[Check(name="equilibrium", status="pass", message="Loads balance.")])
    # every check passed and the status is a warning for the unknown band: the first sentence says so
    assert headline(card).startswith("Passed 1 of 1 checks with a warning on the stress band at standard fidelity; stress band "
                                     "unknown, displacement within about 2 percent;")
    text = card_text(card)
    assert "Warnings: none among the checks; see the error bands." in text and "Warnings: none." not in text
    assert "- (warning) Stress band unknown." in text
    assert "- Displacement within about 2 percent (2-mesh convergence study)." in text


def test_no_nan_reaches_the_card_or_its_json():
    h = [0.1, 0.2, 0.4]
    growing = convergence_band("stress", [100.0 * x**-0.4 for x in h], h)  # no order: the shared module says NaN
    stale = Check(name="error_band.frequency", status="warn", message="Frequency band unknown.", value=float("nan"))
    card = build_card(fidelity="accurate", checks=[*_passes(2), stale], error_bands=[growing])
    assert card.error_band == {"frequency": None, "stress": None} and card.status == "warn"
    assert card.error_band_method["stress"].startswith("unknown: the value does not settle")
    text = card.model_dump_json()
    assert "nan" not in text.lower()
    res = attach(_result(), card)
    assert "nan" not in json.dumps(res.summary).lower()
    assert "nan" not in res.confidence.model_dump_json().lower()


def test_attached_card_survives_the_result_store(workspace):
    from fea.core.testing import box_mesh
    from fea.results.store import load_result, save_result

    card = build_card(fidelity="quick", study_type="static", checks=_passes(2), error_bands={"stress": 0.1},
                      owner_assumptions=["mine"])
    res = attach(_result(), card)
    saved = save_result(workspace, res, box_mesh((1.0, 1.0, 1.0), (1, 1, 1)))
    again = load_result(workspace, saved)
    assert card_from_result(again) == card and again.confidence.error_band["displacement"] is None


def test_gates_that_could_not_run_are_listed_with_their_reason():
    card = build_card(fidelity="accurate", study_type="static", checks=_passes(2)[1:], error_bands={"stress": 0.01},
                      not_run={"equilibrium": "the result carries no reaction forces"})
    fid = next(c for c in card.checks if c.name == "fidelity")
    assert "force and moment balance (the result carries no reaction forces)" in fid.message
    assert fid.details["not_run"]["equilibrium"] == "the result carries no reaction forces"


FILMS = "the film coefficients, which alone put the highest temperature between 59.9 and 63.7 degC"
FILM_ENTRY = {"source": "film coefficients", "text": FILMS, "low": 333.05, "high": 336.85, "unit": "K"}
FILM_LINE = f"  Not in this band, film coefficients: {FILMS} (measured: 333.05 to 336.85 K)."


def _film_band(band):
    return leaving_out(band, "film coefficients", FILMS, low=333.05, high=336.85, unit="K")


def test_a_band_is_never_shown_without_the_error_source_it_leaves_out():
    mesh_only = convergence_band("temperature", [350.0, 350.4, 352.0], [0.5, 1.0, 2.0])
    balance = gates.thermal_balance_gate(12.0, 12.0)
    card = build_card(fidelity="accurate", study_type="electronics_cooling", checks=[balance],
                      error_bands=[_film_band(mesh_only)])
    assert card.error_band["temperature"] == pytest.approx(mesh_only.band)
    assert card.other_errors == {"temperature": [FILM_ENTRY]}  # the contract field, structured
    assert card.error_band_method["temperature"] == "3-mesh convergence study"  # what it leaves out is in other_errors: once
    assert f"temperature within about 0.2 percent, not counting {FILMS};" in headline(card)
    text = card_text(card)
    lines = text.splitlines()
    assert lines[0].count(FILMS) == 1 and sum(FILMS in line for line in lines) == 3  # headline, top facts, under the band
    at = lines.index("Error bands:")
    assert lines[at + 1].startswith("- Temperature within about 0.2 percent (3-mesh convergence study).")
    assert FILMS not in lines[at + 1] and lines[at + 2] == FILM_LINE  # the entry stands directly under its band
    shown = [line for line in card_markdown(card).splitlines() if "emperature within" in line]
    assert shown and all(FILMS in line for line in shown)
    assert any(line.endswith(f"<br>{FILM_LINE.strip()} |") for line in shown)  # same table cell, under the band

    unknown = build_card(fidelity="accurate", study_type="electronics_cooling", checks=[balance],
                         error_bands=[_film_band(unknown_band("temperature", "one mesh gives no error estimate"))])
    assert f"temperature band unknown, not counting {FILMS};" in headline(unknown)
    assert unknown.error_band_method["temperature"] == "unknown: one mesh gives no error estimate"
    lines = card_text(unknown).splitlines()
    at = lines.index("Error bands:")
    assert lines[at + 1] == "- (warning) Temperature band unknown: one mesh gives no error estimate."
    assert lines[at + 2] == FILM_LINE
    stored = attach(ResultSet(study={}, steps=[], provenance=Provenance(backend="test")), unknown)
    assert stored.summary["confidence"]["other_errors"] == {"temperature": [FILM_ENTRY]}
    json.dumps(stored.summary)
    stored.confidence = None  # a result whose card was dropped: the summary and the checks rebuild it
    rebuilt = card_from_result(stored)
    assert rebuilt.other_errors == {"temperature": [FILM_ENTRY]} and FILMS in headline(rebuilt)
    assert card_text(rebuilt) == card_text(unknown)

    plain = build_card(fidelity="accurate", study_type="thermal", checks=[balance], error_bands=[mesh_only])
    assert plain.other_errors == {} and "not counting" not in headline(plain) and "ot in this band" not in card_text(plain)
    diff = compare_cards(card, plain, labels=("cooled", "plain"))
    assert f"cooled's temperature band does not count {FILMS}." in diff.summary


def test_other_errors_can_be_given_to_the_card_and_each_stands_under_its_own_band():
    joints = {"source": "contact_resistance", "text": "the thermal resistance of the joints, which is not modelled."}
    field = {"source": "temperature field", "text": "the error of the temperature field that loads the part"}
    card = build_card(fidelity="accurate", study_type="thermal_stress", checks=_passes(3),
                      error_bands={"stress": 0.03, "displacement": 0.01, "temperature": _film_band(unknown_band(
                          "temperature", "one mesh gives no error estimate"))},
                      other_errors={"temperature": [joints], "stress": [field], "heat_flux": [field]})
    assert [e["source"] for e in card.other_errors["temperature"]] == ["film coefficients", "contact_resistance"]
    assert card.other_errors["stress"] == [field] and "displacement" not in card.other_errors
    assert card.error_band["heat_flux"] is None  # a quantity named only by an error source gets an unknown band
    assert card.error_band_method["stress"] == "stated: given with the run"
    lines = card_text(card).splitlines()
    at = lines.index("Error bands:")
    block = lines[at + 1:at + 9]
    assert block == [
        "- Stress within about 3 percent (stated: given with the run).",
        f"  Not in this band, temperature field: {field['text']}.",
        "- Displacement within about 1 percent (stated: given with the run).",
        "- (warning) Temperature band unknown: one mesh gives no error estimate.",
        FILM_LINE,
        "  Not in this band, contact resistance: the thermal resistance of the joints, which is not modelled.",
        "- (warning) Heat flux band unknown: no evidence was given for this quantity.",
        f"  Not in this band, temperature field: {field['text']}.",
    ]
    assert ("stress within about 3 percent, not counting the error of the temperature field that loads the part, "
            "displacement within about 1 percent, temperature band unknown, not counting") in headline(card)
    with pytest.raises(InputError):
        build_card(fidelity="quick", error_bands={"stress": 0.03}, other_errors={"stress": [{"source": "x"}]})
    # a card put together by hand, with entries only in the contract field, prints them too
    by_hand = ConfidenceCard(status="warn", fidelity="quick", error_band={"temperature": 0.01},
                             other_errors={"temperature": [FILM_ENTRY], "stress": [field]})
    lines = card_text(by_hand).splitlines()
    at = lines.index("Error bands:")
    assert lines[at + 1:at + 5] == ["- (warning) Stress band unknown.", f"  Not in this band, temperature field: {field['text']}.",
                                    "- Temperature within about 1 percent.", FILM_LINE]
    assert f"not counting {FILMS}" in headline(by_hand)




def test_the_card_never_shows_two_checks_for_the_same_thing():
    """The CalculiX runner calls its checks force_balance and heat_balance; the card has them as equilibrium and thermal_balance."""
    theirs = Check(name="force_balance", status="pass", value=2e-9, limit=1e-6,
                   message="applied load plus support reaction is 2.00e-09 of the load (reaction from the dat file, 6 digits)")
    mine = gates.equilibrium_gate([10.0, 0.0, 0.0], [-10.0, 0.0, 0.0])
    card = build_card(fidelity="accurate", study_type="static", checks=[*_passes(2), mine, theirs],
                      error_bands={"stress": 0.01, "displacement": 0.01})
    names = [c.name for c in card.checks]
    assert names.count("equilibrium") == 1 and "force_balance" not in names
    kept = next(c for c in card.checks if c.name == "equilibrium")
    assert kept.message == mine.message and kept.details["also_reported"][0]["name"] == "force_balance"
    assert card_text(card).count("support reaction") == 0 and "3 of 3 checks" in headline(card)

    # only the runner's own check: it stands for the card's gate (the fidelity note does not list it as not run)
    plain = _passes(2)[1:]  # no fidelity note handed in: the card writes its own
    alone = build_card(fidelity="accurate", study_type="static", checks=[*plain, theirs],
                       error_bands={"stress": 0.01, "displacement": 0.01})
    assert [c.name for c in alone.checks if c.kind == "gate"] == ["gate_0", "gate_1", "equilibrium"]
    note = next(c for c in alone.checks if c.name == "fidelity").message
    run, not_run = note.split("Not run: ")
    assert "force and moment balance" in run and "force and moment balance" not in not_run and "solver residual" in not_run
    assert "| PASS | Force balance (CalculiX) |" in card_markdown(alone)  # titled as what the runner checked

    # the runner's check failed where the one measured here passed: the failure is the one shown
    bad = theirs.model_copy(update={"status": "fail", "value": 0.2, "message": "applied load plus support reaction is 2.00e-01 of the load"})
    card = build_card(fidelity="accurate", study_type="static", checks=[*_passes(2), mine, bad],
                      error_bands={"stress": 0.01, "displacement": 0.01})
    assert card.status == "fail" and [c.status for c in card.checks if c.name == "equilibrium"] == ["fail"]
    assert "Failed 1 of 3 checks (force balance (calculix))" in headline(card)
    heat = build_card(fidelity="quick", study_type="thermal", checks=[
        Check(name="heat_balance", status="pass", value=1e-7, message="heat balances"),
        gates.thermal_balance_gate(12.0, 12.0)], error_bands={"temperature": 0.01})
    assert [c.name for c in heat.checks if c.kind == "gate"] == ["thermal_balance"]
    both = compare_cards(alone, build_card(fidelity="accurate", study_type="static", checks=[*plain, mine],
                                           error_bands={"stress": 0.01, "displacement": 0.01}))
    assert not any("only on" in line for line in both.summary)  # the same gate on both cards, whoever ran it
