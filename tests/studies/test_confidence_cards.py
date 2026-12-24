"""Three made-up runs for the confidence-card tests: a clean accurate run, a quick run with a warning,
and a run whose peak stress sits on a singularity. Numbers are invented but self-consistent."""

from __future__ import annotations

from fea.core.geometry import GateCheck, GateReport, HealingRecord
from fea.core.results import Assumption, ConfidenceCard
from fea.studies.confidence import build_card
from fea.studies.errorband import (
    CalibrationPair,
    QuickCalibration,
    calibrated_band,
    convergence_band,
    solver_agreement_band,
)
from fea.studies.gates import (
    energy_gate,
    equilibrium_gate,
    geometry_gates,
    healing_assumptions,
    mesh_gates,
    residual_gate,
    stress_peak_gate,
)

OWNER = ["The bracket is bolted rigidly at the two holes.", "The 500 N load is static.",
         "Aluminium 6061-T6 from the library is right for this part."]
DEFAULTS_TEXT = ["Linear elastic material.", "Small deformation.", "The load is spread evenly over the top face.",
                 "Reference temperature 20 degC."]


def _clean_gate_report() -> GateReport:
    return GateReport(passed=True, checks=[
        GateCheck(code="valid_solid", severity="fail", passed=True, message="valid solid"),
        GateCheck(code="closed", severity="fail", passed=True, message="closed"),
        GateCheck(code="tiny_edge", severity="warn", passed=True, message="no tiny edges"),
    ])


def _defaults() -> list[Assumption]:
    return [Assumption(text=t, source="default", topic="physics") for t in DEFAULTS_TEXT]


def _static_gates(peak_error: float | None, singular: bool | str = False, fidelity: str = "accurate",
                  peak: float = 248e6, location: str = "inner fillet",
                  min_quality: float = 0.31, n_poor: int = 2):
    applied = [0.0, 0.0, -500.0, 12.5, 0.0, 0.0]
    reaction = [0.0, 1e-3, 500.004, -12.5001, 0.0, 0.0]
    return [
        residual_gate(3.2e-12),
        equilibrium_gate(applied, reaction, length_scale=0.12),
        energy_gate(0.5 * 500.0 * 4.05e-4, 0.1012497),
        *mesh_gates({"n_elements": 48210, "min_quality": min_quality, "n_inverted": 0, "n_poor": n_poor,
                     "min_elements_through_thickness": 2 if fidelity == "accurate" else 1}),
        *geometry_gates(_clean_gate_report()),
        stress_peak_gate(peak, {"feature": location, "face": 14}, peak_error, singular, fidelity=fidelity),
    ]


def accurate_clean_card() -> ConfidenceCard:
    h = [0.5e-3, 1.0e-3, 2.0e-3]
    stress = convergence_band("stress", [248.0e6, 244.1e6, 228.9e6], h)
    disp = convergence_band("displacement", [0.4050e-3, 0.40466e-3, 0.40195e-3], h)
    agree = solver_agreement_band("displacement", 0.4050e-3, 0.40500003e-3, solver_a="in-house GPU",
                                  solver_b="CalculiX")
    return build_card(fidelity="accurate", study_type="static", checks=_static_gates(0.021),
                      assumptions=_defaults(), owner_assumptions=OWNER, error_bands=[stress, disp, agree])


def quick_warning_card() -> ConfidenceCard:
    cal = QuickCalibration(quantity="displacement", source="5 bracket variants solved both ways", pairs=[
        CalibrationPair(quick=0.398, accurate=0.405), CalibrationPair(quick=0.501, accurate=0.508),
        CalibrationPair(quick=0.612, accurate=0.624), CalibrationPair(quick=0.355, accurate=0.360),
        CalibrationPair(quick=0.47, accurate=0.478)])
    bands = [calibrated_band("displacement", cal), calibrated_band("stress", None)]
    checks = _static_gates(0.09, fidelity="quick", min_quality=0.08, n_poor=40)
    return build_card(fidelity="quick", study_type="static", checks=checks, assumptions=_defaults(),
                      owner_assumptions=OWNER, error_bands=bands)


def singular_peak_card() -> ConfidenceCard:
    h = [0.5e-3, 1.0e-3, 2.0e-3]
    stress = convergence_band("stress", [412e6, 361e6, 318e6], h)  # keeps rising: singular
    disp = convergence_band("displacement", [0.4050e-3, 0.40466e-3, 0.40195e-3], h)
    checks = _static_gates(None, singular="sharp re-entrant corner", peak=412e6, location="inside corner")
    healing = [HealingRecord(operation="merge faces", message="merged two sliver faces into one", where=[7, 8],
                             max_deviation=0.15e-3, within_tolerance=False)]
    checks += geometry_gates(None, healing)[1:]  # the gate itself passed above; add the healing change
    assumptions = [*_defaults(), *healing_assumptions(healing)]
    return build_card(fidelity="accurate", study_type="static", checks=checks, assumptions=assumptions,
                      owner_assumptions=OWNER, error_bands=[stress, disp])


# ----------------------------------------------------------------------------- tests on the three cards
def test_clean_accurate_card_reads_well():
    from fea.studies.confidence import card_text, headline

    card = accurate_clean_card()
    assert card.status == "pass"
    assert headline(card) == ("Passed 8 of 8 checks at accurate fidelity; stress within about 2 percent, "
                              "displacement within about 0.04 percent; 3 assumptions are yours, 4 are defaults.")
    text = card_text(card)
    assert text.splitlines()[3].startswith("1. Error bands: stress within about 2 percent (3-mesh convergence study)")
    assert "Warnings: none." in text and "Failed: none." in text
    assert "says nothing about mesh error" in text  # solver agreement labelled for what it is
    assert len(text.splitlines()) < 50


def test_quick_card_with_warning_reads_well():
    from fea.studies.confidence import card_text, headline

    card = quick_warning_card()
    assert card.status == "warn" and card.fidelity == "quick"
    h = headline(card)
    assert h.startswith("Passed 6 of 8 checks with 2 warnings at quick fidelity; stress band unknown")
    text = card_text(card)
    assert "does not invent a band" in text and "Only 1 element through the thinnest wall" in text
    assert "lower" not in text.lower().replace("lowest", "")  # never suggests lowering anything


def test_singular_peak_card_reads_well():
    from fea.studies.confidence import card_text, headline

    card = singular_peak_card()
    assert card.status == "fail"
    assert headline(card).startswith("Failed 1 of 9 checks (peak stress) with 1 warning at accurate fidelity; "
                                     "stress band unknown")
    lines = card_text(card).splitlines()
    assert lines[3].startswith("1. Peak von Mises stress 412 MPa at the inside corner (face 14) sits on a suspected "
                               "singularity")
    assert lines[4].startswith("2. Healing changed the geometry beyond tolerance")  # stated prominently
    assert "does not settle" in lines[5]


def test_three_cards_round_trip_json():
    from fea.studies.confidence import card_text

    for make in (accurate_clean_card, quick_warning_card, singular_peak_card):
        card = make()
        again = ConfidenceCard.model_validate_json(card.model_dump_json())
        assert again == card and card_text(again) == card_text(card)
