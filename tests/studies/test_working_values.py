"""The working values that research/synthesis/working-assumptions.md states are the values of the code.

Each test names the row of that document. A value that is changed on purpose is changed in both places and here.
"""

from fea.core.study import Contact, StudySpec
from fea.studies.gates import DEFAULTS as GATES
from fea.studies.gates import fidelity_gate
from fea.studies.preflight import PreflightLimits, check_study


def test_error_bands_and_peak_limits():
    """Rows band-targets and peak-stress-limits."""
    assert GATES.band_targets["accurate"] == {"displacement": 0.01, "stress": 0.05, "frequency": 0.02, "buckling_factor": 0.03, "temperature": 0.01,
                                              "higher_frequencies": 0.02, "higher_buckling_factors": 0.03}
    assert GATES.band_targets["quick"] == {"displacement": 0.05, "stress": 0.15, "frequency": 0.05, "buckling_factor": 0.10, "temperature": 0.05,
                                           "higher_frequencies": 0.05, "higher_buckling_factors": 0.10}
    assert (GATES.band_target_other["accurate"], GATES.band_target_other["quick"]) == (0.05, 0.15)
    assert [(GATES.stress_peak_pass[f], GATES.stress_peak_fail[f]) for f in ("accurate", "quick")] == [(0.05, 0.10), (0.15, 0.30)]


def test_one_mesh_and_mesh_series_bands():
    """Rows one-mesh-stress-band, one-mesh-mode-bands, temperature-band and mesh-series-bands."""
    g = GATES
    assert g.estimator_effectivity == (0.73, 1.05) and g.estimator_max_reliable == 0.3
    assert (g.mode_error_safety, g.mode_min_through_thickness, g.mode_max_estimate) == (4.0, 2.0, 0.1)
    assert (g.temperature_error_safety, g.temperature_error_floor) == (1.0, 1e-4)
    assert (g.gci_safety_three_mesh, g.gci_safety_two_mesh, g.least_squares_safety, g.two_mesh_order, g.min_refinement_ratio) == (1.25, 3.0, 3.0, 1.0, 1.3)


def test_balance_and_buckling_gates():
    """Rows balance-gates and buckling-yields-first."""
    g = GATES
    assert [(g.equilibrium_pass, g.equilibrium_fail), (g.energy_pass, g.energy_fail), (g.thermal_balance_pass, g.thermal_balance_fail),
            (g.residual_pass, g.residual_fail), (g.eigen_residual_pass, g.eigen_residual_fail), (g.symmetry_pass, g.symmetry_fail)] == [
                (1e-3, 1e-2), (1e-4, 1e-2), (1e-3, 1e-2), (1e-8, 1e-6), (1e-6, 1e-4), (0.02, 0.10)]
    assert (g.yield_volume_share, g.mode_edge_elements, g.mode_local_volume) == (0.05, 3.0, 0.01)


def test_study_defaults():
    """Rows number-of-modes, reference-temperature, load-steps, event-time-scheme and contact-kind."""
    s = StudySpec.model_validate({"name": "s", "type": "dynamic", "materials": [{"material": "steel"}], "transient": {"duration": 1.0}})
    assert (s.modal.n_modes, s.modal.min_frequency, s.modal.max_frequency, s.buckling.n_modes) == (6, None, None, 3)
    assert s.reference_temperature == s.thermal_options.initial_temperature == 293.15
    n = s.nonlinear
    assert (n.initial_increment, n.min_increment, n.max_increment, n.max_increments) == (0.1, 1e-6, 1.0, 500)
    assert s.transient.scheme == "implicit"
    assert Contact(faces_a={"by": "id", "ids": [1]}, faces_b={"by": "id", "ids": [2]}).kind == "bonded"


def test_25_blocks_and_200_warns():
    """Section Temperatures: a bare 25 stops the run, 200 warns, above 2,000 warns."""
    def verdict(value):
        study = StudySpec.model_validate({"name": "s", "type": "thermal", "materials": [{"material": "steel"}],
                                          "thermal": [{"kind": "fixed_temperature", "faces": {"by": "id", "ids": [1]}, "temperature": value}]})
        return [c.status for c in check_study(study) if c.name == "temperature_plausible"]

    assert [verdict(v) for v in (25, 200, 300, 2100)] == [["fail"], ["warn"], [], ["warn"]]
    assert PreflightLimits().cool_temperature_range == (173.15, 253.15)


def test_a_quick_card_does_not_promise_a_calibration_that_no_run_has():
    """No run hands ``errorband.calibrated_band`` any pairs of quick and accurate results, so the card must not speak of them."""
    said = fidelity_gate("quick").message
    assert "Quick fidelity trades accuracy for speed" in said and "calibration" not in said and "wider targets" in said
