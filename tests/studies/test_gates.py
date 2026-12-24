"""Run gates: pass, warn and fail at and around each limit, and the awkward cases."""

import math

import numpy as np
import pytest

from fea.core.errors import InputError
from fea.core.geometry import GateCheck, GateReport, HealingRecord
from fea.core.results import Check
from fea.studies import gates
from fea.studies.gates import (
    DEFAULTS,
    GateDefaults,
    about_percent_text,
    eigen_gates,
    energy_gate,
    equilibrium_gate,
    fidelity_gate,
    geometry_gates,
    healing_assumptions,
    mesh_gates,
    nodal_resultant,
    nonlinear_gates,
    percent_text,
    residual_gate,
    stress_peak_gate,
    symmetry_gate,
    thermal_balance_gate,
)


def _status(checks, name):
    return next(c.status for c in checks if c.name == name)


# ----------------------------------------------------------------------------- residual
@pytest.mark.parametrize(("r", "expect"), [
    (0.0, "pass"), (1e-12, "pass"), (1e-8, "pass"), (1.0000001e-8, "warn"), (1e-6, "warn"), (1.01e-6, "fail"),
    (math.nan, "fail"), (math.inf, "fail"),
])
def test_residual_gate_around_limit(r, expect):
    c = residual_gate(r)
    assert c.status == expect and c.name == "solver_residual"
    assert c.limit == DEFAULTS.residual_pass


def test_residual_gate_explicit_limit_scales_fail_limit():
    assert residual_gate(5e-10, 1e-10).status == "warn"  # fail limit becomes 1e-8
    assert residual_gate(2e-8, 1e-10).status == "fail"
    assert residual_gate(None).status == "warn"
    with pytest.raises(InputError):
        residual_gate(-1.0)
    with pytest.raises(InputError):
        residual_gate(1e-9, 0.0)


# ----------------------------------------------------------------------------- equilibrium
def test_equilibrium_gate_force_around_limit():
    applied = [0.0, 0.0, -1000.0]
    assert equilibrium_gate(applied, [0, 0, 1000.0]).status == "pass"
    assert equilibrium_gate(applied, [0, 0, 999.0]).status == "pass"  # 0.1 % exactly
    assert equilibrium_gate(applied, [0, 0, 998.9]).status == "warn"  # 0.11 %
    assert equilibrium_gate(applied, [0, 0, 990.0]).status == "warn"  # 1 %
    assert equilibrium_gate(applied, [0, 0, 989.0]).status == "fail"
    # wrong sign convention (reaction reported as the force on the support) fails loudly
    assert equilibrium_gate(applied, [0, 0, -1000.0]).status == "fail"


def test_equilibrium_gate_moment_uses_length_scale():
    applied = [0.0, 0.0, -1000.0, 0.0, 100.0, 0.0]  # 1000 N at 0.1 m arm
    good = [0.0, 0.0, 1000.0, 0.0, -100.0, 0.0]
    assert equilibrium_gate(applied, good, length_scale=0.2).status == "pass"
    off = [0.0, 0.0, 1000.0, 0.0, -98.0, 0.0]  # 2 N m out of max(100, 1000 * 0.2) = 200 -> 1 %
    c = equilibrium_gate(applied, off, length_scale=0.2)
    assert c.status == "warn" and c.value == pytest.approx(0.01)
    # load through the reference point: the moment scale comes from force x length
    c = equilibrium_gate([0, 0, -1000.0, 0, 0, 0], [0, 0, 1000.0, 0, 0.05, 0], length_scale=0.1)
    assert c.status == "pass" and c.value == pytest.approx(0.05 / 100.0)
    # without a length scale a moment imbalance on a zero applied moment cannot be judged
    assert equilibrium_gate([0, 0, -1000.0, 0, 0, 0], [0, 0, 1000.0, 0, 0.05, 0]).status == "warn"


def test_equilibrium_gate_zero_applied_resultant_by_design():
    # pure thermal load: reactions are large individually but sum to round-off
    rng = np.random.default_rng(0)
    pts = rng.random((50, 3))
    f = rng.normal(size=(50, 3)) * 1e4
    f -= f.mean(axis=0)  # self-equilibrated forces
    # make moments vanish too: project out the moment by solving for a correction is overkill; check force only
    res, ref = nodal_resultant(pts, f)
    assert np.linalg.norm(res[:3]) < 1e-9 * ref
    c = equilibrium_gate([0.0, 0.0, 0.0], res[:3], reference_magnitude=ref)
    assert c.status == "pass" and "reference" in c.message
    # the same reactions with a real net force of 1 % of the reference fail
    bad = res[:3] + np.array([0.0, 0.0, 0.01 * ref * 1.5])
    assert equilibrium_gate([0.0, 0.0, 0.0], bad, reference_magnitude=ref).status == "fail"
    # zero applied, no reference: cannot be judged
    assert equilibrium_gate([0, 0, 0], [0, 0, 1e-9]).status == "warn"
    assert equilibrium_gate([0, 0, 0], [0, 0, 0]).status == "pass"


def test_equilibrium_gate_nothing_supported():
    assert equilibrium_gate([0, 0, -10.0], None).status == "fail"
    assert equilibrium_gate([0, 0, 0.0], None).status == "info"
    with pytest.raises(InputError):
        equilibrium_gate([0, 0], [0, 0])
    with pytest.raises(InputError):
        equilibrium_gate([0, 0, 1.0], [0, 0, 1.0, 0, 0, 0])


def test_nodal_resultant_moment():
    out, total = nodal_resultant([[1.0, 0.0, 0.0], [0.0, 0.0, 0.0]], [[0.0, 0.0, 10.0], [0.0, 0.0, -10.0]])
    assert np.allclose(out[:3], 0.0) and np.allclose(out[3:], [0.0, -10.0, 0.0]) and total == 20.0
    out, _ = nodal_resultant([[1.0, 0.0, 0.0]], [[0.0, 0.0, 10.0]], about=(1.0, 0.0, 0.0))
    assert np.allclose(out[3:], 0.0)


# ----------------------------------------------------------------------------- energy
def test_energy_gate():
    assert energy_gate(1.0, 1.0).status == "pass"
    assert energy_gate(1.0, 1.0 - 1e-4).status == "pass"
    assert energy_gate(1.0, 0.999).status == "warn"
    assert energy_gate(1.0, 0.9901).status == "warn"
    assert energy_gate(1.0, 0.98).status == "fail"
    assert energy_gate(2.0, 1.0).status == "fail"  # f.u not halved: caught
    assert energy_gate(1.0, -1.0).status == "fail"
    assert energy_gate(0.0, 0.0).status == "pass"
    assert energy_gate(1.0, 5.0, applicable=False).status == "info"


# ----------------------------------------------------------------------------- symmetry
def test_symmetry_gate():
    a = np.array([[1.0, 0.0, 2.0], [0.5, 0.1, 1.0]])
    assert symmetry_gate(a, a).status == "pass"
    assert symmetry_gate(a, a + [[0.0, 0.0, 0.04]]).status == "pass"  # 2 % of peak 2.0
    assert symmetry_gate(a, a + [[0.0, 0.0, 0.1]]).status == "warn"  # 5 %
    assert symmetry_gate(a, a + [[0.0, 0.0, 0.3]]).status == "fail"  # 15 %
    assert symmetry_gate([], []).status == "info"
    assert symmetry_gate(np.zeros(4), np.zeros(4)).status == "pass"
    with pytest.raises(InputError):
        symmetry_gate(np.zeros(3), np.zeros(4))


# ----------------------------------------------------------------------------- eigen
def test_eigen_gates_pass_warn_fail():
    ok = eigen_gates([1e-10, 3e-9, 1e-7], 0.0, 6, 6)
    assert [c.status for c in ok] == ["pass", "pass", "pass"]
    assert _status(eigen_gates([1e-10, 5e-6]), "eigen_residual") == "warn"
    c = eigen_gates([1e-10, 5e-4, 1e-9])[0]
    assert c.status == "fail" and "2" in c.message
    assert _status(eigen_gates([1e-10, math.nan]), "eigen_residual") == "fail"
    assert _status(eigen_gates([1e-9], 1e-8), "eigen_determinism") == "pass"
    assert _status(eigen_gates([1e-9], 1e-6), "eigen_determinism") == "warn"
    assert _status(eigen_gates([1e-9], 1e-3), "eigen_determinism") == "fail"


def test_eigen_gates_awkward_cases():
    single = eigen_gates([2e-12])
    assert len(single) == 1 and single[0].status == "pass" and "The mode" in single[0].message
    assert eigen_gates([])[0].status == "fail"
    # determinism not run: no check (the fidelity gate lists it as not done)
    assert [c.name for c in eigen_gates([1e-9], None, 0, 0)] == ["eigen_residual", "rigid_body_modes"]
    assert _status(eigen_gates([1e-9], None, 0, 0), "rigid_body_modes") == "pass"
    assert _status(eigen_gates([1e-9], None, 7, 6), "rigid_body_modes") == "fail"  # mechanism
    assert _status(eigen_gates([1e-9], None, 5, 6), "rigid_body_modes") == "fail"  # missed a free mode
    assert _status(eigen_gates([1e-9], None, 3, None), "rigid_body_modes") == "info"
    assert "buckling mode" in eigen_gates([1e-9, 1e-9], kind="buckling")[0].message


# ----------------------------------------------------------------------------- heat balance
def test_thermal_balance_gate():
    assert thermal_balance_gate(100.0, 100.0).status == "pass"
    assert thermal_balance_gate(100.0, 99.9).status == "pass"
    assert thermal_balance_gate(100.0, 99.5).status == "warn"
    assert thermal_balance_gate(100.0, 98.0).status == "fail"
    assert thermal_balance_gate(100.0, 60.0, stored_rate=40.0).status == "pass"  # transient
    assert thermal_balance_gate(0.0, 0.0).status == "pass"
    assert thermal_balance_gate(math.nan, 1.0).status == "fail"


# ----------------------------------------------------------------------------- nonlinear
def test_nonlinear_gates():
    clean = [{"index": i, "load_factor": 0.25 * (i + 1), "iterations": 4} for i in range(4)]
    out = nonlinear_gates(clean, max_iterations=16)
    assert [c.status for c in out] == ["pass", "pass", "pass"]
    with_cuts = [*clean[:2], {"index": 2, "load_factor": 0.75, "iterations": 16, "converged": False, "cutback": True},
                 {"index": 3, "load_factor": 0.625, "iterations": 9}, {"index": 4, "load_factor": 1.0, "iterations": 16}]
    out = nonlinear_gates(with_cuts, max_iterations=16)
    assert _status(out, "nonlinear_converged") == "pass"
    assert _status(out, "nonlinear_cutbacks") == "pass"
    assert _status(out, "nonlinear_iteration_limit") == "warn"  # increment 4 accepted on the last iteration
    stopped = [*clean[:2], {"index": 2, "load_factor": 0.6, "iterations": 16, "converged": False, "cutback": True}]
    c = nonlinear_gates(stopped)[0]
    assert c.status == "fail" and "50 percent" in c.message and c.value == pytest.approx(0.5)
    many = [{"load_factor": 0.1, "converged": False, "cutback": True}] * 6 + [{"load_factor": 1.0}]
    assert _status(nonlinear_gates(many), "nonlinear_cutbacks") == "warn"
    assert nonlinear_gates([])[0].status == "fail"
    assert len(nonlinear_gates(clean)) == 2  # no iteration limit given: no check for it


# ----------------------------------------------------------------------------- mesh
def test_mesh_gates():
    good = mesh_gates({"n_elements": 10000, "min_quality": 0.35, "n_inverted": 0, "n_poor": 5,
                       "min_elements_through_thickness": 3, "other_key": 1})
    assert [c.status for c in good] == ["pass", "pass", "pass"]
    low = mesh_gates({"n_elements": 10000, "min_quality": 0.05, "n_inverted": 0, "n_poor": 5})
    assert _status(low, "mesh_quality") == "warn"
    many_poor = mesh_gates({"n_elements": 10000, "min_quality": 0.15, "n_inverted": 0, "n_poor": 11})
    assert _status(many_poor, "mesh_quality") == "warn"
    at_limit = mesh_gates({"n_elements": 10000, "min_quality": 0.15, "n_inverted": 0, "n_poor": 10})
    assert _status(at_limit, "mesh_quality") == "pass"
    bad = mesh_gates({"n_elements": 100, "min_quality": -0.2, "n_inverted": 3})
    assert _status(bad, "mesh_validity") == "fail"
    assert _status(mesh_gates({"min_quality": 0.0}), "mesh_validity") == "fail"
    thin = mesh_gates({"min_quality": 0.3, "n_inverted": 0, "min_elements_through_thickness": 1})
    assert _status(thin, "mesh_through_thickness") == "warn"
    unknown = mesh_gates({})
    assert _status(unknown, "mesh_validity") == "warn" and _status(unknown, "mesh_quality") == "warn"


# ----------------------------------------------------------------------------- geometry
def _report(passed=True, warn=False):
    checks = [GateCheck(code="closed", severity="fail", passed=passed, message="shell is not closed", where=[3]),
              GateCheck(code="tiny_edge", severity="warn", passed=not warn, message="2 tiny edges", where=[4, 5])]
    return GateReport(passed=passed, checks=checks)


def test_geometry_gates_outcomes():
    assert geometry_gates(_report())[0].status == "pass"
    w = geometry_gates(_report(warn=True))[0]
    assert w.status == "warn" and "tiny edges" in w.message and "faces 4, 5" in w.message
    f = geometry_gates(_report(passed=False))[0]
    assert f.status == "fail" and "face 3" in f.message
    assert geometry_gates(None)[0].status == "warn"


def test_geometry_gates_healing_beyond_tolerance_is_prominent():
    healing = [HealingRecord(operation="fix small faces", message="removed a sliver", where=[9],
                             max_deviation=2e-6, within_tolerance=True),
               HealingRecord(operation="sew", message="closed a 0.2 mm gap", where=[2, 3], max_deviation=2e-4,
                             within_tolerance=False)]
    out = geometry_gates(_report(), healing)
    beyond = [c for c in out if c.name == "geometry_healing" and c.status == "warn"]
    assert len(beyond) == 1 and "beyond tolerance" in beyond[0].message and "0.2 mm" in beyond[0].message
    assert "owner's OK" in beyond[0].message
    small = [c for c in out if c.name == "geometry_healing" and c.status == "info"]
    assert len(small) == 1 and "1 change" in small[0].message
    approved = geometry_gates(_report(), healing, healing_approved=True)
    assert all(c.status != "warn" for c in approved)
    strict = geometry_gates(_report(), healing, defaults=GateDefaults(unapproved_healing_status="fail"))
    assert any(c.status == "fail" for c in strict)
    a = healing_assumptions(healing)
    assert len(a) == 1 and a[0].source == "engine" and a[0].topic == "geometry"
    assert healing_assumptions(healing, approved=True)[0].source == "owner"


# ----------------------------------------------------------------------------- peak stress
def test_stress_peak_gate():
    loc = {"feature": "inner fillet", "face": 12, "point": [0.01, 0.02, 0.0]}
    c = stress_peak_gate(250e6, loc, 0.03)
    assert c.status == "pass" and "250 MPa" in c.message and "inner fillet" in c.message and "face 12" in c.message
    assert c.value == 0.03 and c.limit == 0.05  # value and limit are both relative errors
    assert stress_peak_gate(250e6, loc, 0.05).status == "pass"
    assert stress_peak_gate(250e6, loc, 0.07).status == "warn"
    assert stress_peak_gate(250e6, loc, 0.12).status == "fail"
    assert stress_peak_gate(250e6, loc, 0.12, fidelity="quick").status == "pass"
    assert stress_peak_gate(250e6, "the hole edge", None).status == "warn"
    with pytest.raises(InputError):
        stress_peak_gate(1.0, None, 0.0, fidelity="medium")


def test_stress_peak_singular_fails_however_fine_the_mesh():
    c = stress_peak_gate(900e6, "the re-entrant corner", 0.001, "sharp re-entrant corner")
    assert c.status == "fail" and "singularity" in c.message and "not converged" in c.message
    # the failure says which numbers of the result still hold (was: the advice alone, as if the whole result were lost)
    assert "Read the stress a short distance away, or add a fillet. The other numbers of this result usually still hold: " in c.message
    assert c.message.endswith("the deflection and the reaction forces are hardly touched by such a peak, and neither is the stress away "
                              "from it. Their own checks and error bands on this card say how well.")
    assert stress_peak_gate(900e6, None, 0.0, True).status == "fail"
    soft = GateDefaults(singular_peak_status="warn")
    assert stress_peak_gate(900e6, None, 0.0, "point load", defaults=soft).status == "warn"
    point = stress_peak_gate(900e6, None, 0.0, "stress climbing steeply into one node", singular_kind="point")
    assert point.status == "fail" and "or spread the load or the support over an area. The other numbers of this result usually" in point.message
    with pytest.raises(InputError) as caught:
        stress_peak_gate(900e6, None, 0.0, "x", singular_kind="crack")
    assert caught.value.code == "bad_singular_kind"


def test_stress_peak_at_the_rim_of_a_support_is_a_warning_with_its_own_advice():
    """The owner's decision: an artefact of the ideal support warns; a re-entrant edge of the part fails."""
    c = stress_peak_gate(900e6, {"face": 1, "node": 7}, 0.001, "edge of a fixed support", singular_kind="support")
    assert c.status == "warn" and c.value is None and c.limit is None
    assert c.message == ("Peak von Mises stress 900 MPa at face 1, node 7 sits at the rim of a support (edge of a fixed "
                         "support): the stress there has no converged value and keeps rising as the mesh is refined, so "
                         "no stress band is given. Read the stress away from the support: an ideal support is stiffer "
                         "than any real one.")
    assert "fillet" not in c.message
    hard = GateDefaults(support_rim_peak_status="fail")  # the owner can make it a failure again
    assert stress_peak_gate(900e6, None, 0.0, "edge of a contact face", singular_kind="support", defaults=hard).status == "fail"
    # the two settings are separate: softening the re-entrant edge does not touch the rim, and the other way round
    assert stress_peak_gate(900e6, None, 0.0, "sharp re-entrant edge", defaults=hard).status == "fail"
    assert DEFAULTS.singular_peak_status == "fail" and DEFAULTS.support_rim_peak_status == "warn"


def test_stress_peak_at_the_edge_of_a_load_along_the_surface_is_a_warning_with_its_own_advice():
    c = stress_peak_gate(900e6, {"face": 1, "node": 7}, 0.001, "edge of a load along a smooth surface", singular_kind="load")
    assert c.status == "warn" and c.value is None and c.limit is None
    assert c.message == ("Peak von Mises stress 900 MPa at face 1, node 7 sits at the edge of a load (edge of a load along a "
                         "smooth surface): the stress there has no converged value and keeps rising slowly as the mesh is "
                         "refined, so no stress band is given. Read the stress a few elements away from the edge of the "
                         "load: a real load fades out, it does not stop at a line.")
    hard = GateDefaults(load_edge_peak_status="fail")
    assert stress_peak_gate(900e6, None, 0.0, "x", singular_kind="load", defaults=hard).status == "fail"
    assert stress_peak_gate(900e6, None, 0.0, "x", singular_kind="support", defaults=hard).status == "warn"  # a setting of its own


def test_the_advice_is_worded_once():
    from fea.results import singular

    assert gates.SINGULAR_ADVICE == singular.ADVICE


def test_a_stress_field_that_cannot_be_read_fails_the_peak_check():
    c = stress_peak_gate(math.nan, unusable="the stress is not a finite number at 3 of 125 nodes")
    assert c.status == "fail" and c.name == "stress_peak" and c.value is None
    assert c.message == ("The stress of this result cannot be used: the stress is not a finite number at 3 of 125 nodes. "
                         "No peak stress and no stress band can be stated.")
    assert stress_peak_gate(math.nan, None, 0.0).status == "fail"  # a peak that is not a number fails too
    assert stress_peak_gate(math.inf, None, 0.0).status == "fail"


# ----------------------------------------------------------------------------- one check per thing checked
def test_alias_table_names_the_card_checks_the_calculix_runner_reports_under_other_names():
    assert gates.CHECK_ALIASES == {"force_balance": "equilibrium", "heat_balance": "thermal_balance"}
    theirs = Check(name="force_balance", status="pass", value=2e-9, limit=1e-6, message="applied load plus support "
                   "reaction is 2.00e-09 of the load", details={"source": "dat"})
    other = Check(name="mesh_quality", status="pass", message="ok")
    out = gates.canonical_checks([other, theirs])
    assert [c.name for c in out] == ["mesh_quality", "equilibrium"] and out[0] is other
    assert out[1].details == {"source": "dat", "reported_as": "force_balance"} and out[1].message == theirs.message
    assert theirs.name == "force_balance"  # the runner's check is not touched


@pytest.mark.parametrize(("mine", "theirs", "kept"), [
    ("pass", "pass", "mine"), ("warn", "warn", "mine"), ("fail", "fail", "mine"),  # alike: the one measured here
    ("pass", "fail", "theirs"), ("pass", "warn", "theirs"), ("warn", "fail", "theirs"),  # else the worse verdict
    ("fail", "pass", "mine"), ("warn", "pass", "mine"), ("pass", "info", "mine"), ("info", "pass", "theirs"),
])
def test_of_an_alias_and_the_check_it_stands_for_one_is_kept(mine, theirs, kept):
    a = Check(name="thermal_balance", status=mine, value=1e-9, message="measured here")
    b = Check(name="heat_balance", status=theirs, value=3e-4, message="from the dat file")
    for order in ([a, b], [b, a]):
        out = gates.canonical_checks(order)
        assert [c.name for c in out] == ["thermal_balance"]
        got = out[0]
        if kept == "mine":
            assert got.message == "measured here" and "reported_as" not in got.details
            assert got.details["also_reported"] == [{"name": "heat_balance", "status": theirs, "message": "from the dat file",
                                                     "value": 3e-4}]
        else:
            assert got.message == "from the dat file" and got.details["reported_as"] == "heat_balance"
            assert got.details["also_reported"] == [{"name": "thermal_balance", "status": mine, "message": "measured here",
                                                     "value": 1e-9}]
    # two checks under the card's own name are left alone: that is not an alias
    twice = gates.canonical_checks([a, a.model_copy(update={"message": "again"})])
    assert [c.message for c in twice] == ["measured here", "again"]


# ----------------------------------------------------------------------------- fidelity
def test_fidelity_gate():
    checks = [Check(name=n, status="pass", message="") for n in DEFAULTS.required_checks["static"]]
    c = fidelity_gate("accurate", study_type="static", checks=checks, convergence_meshes=3)
    assert c.status == "info" and "3-mesh" in c.message and "Every gate" in c.message
    c = fidelity_gate("accurate", study_type="static", checks=checks[:-1], convergence_meshes=3)
    assert c.status == "warn" and "peak stress" in c.message and c.value == 1.0
    c = fidelity_gate("accurate", study_type="static", checks=checks)
    assert c.status == "warn" and "no mesh-convergence evidence" in c.message
    assert fidelity_gate("accurate", study_type="static", checks=checks, error_estimate=True).status == "info"
    q = fidelity_gate("quick", study_type="static", checks=checks[:2])
    assert q.status == "info" and "Not run" in q.message and "the owner's setting" in q.message
    assert "lower" not in q.message  # never suggests a lower fidelity
    with pytest.raises(InputError):
        fidelity_gate("fast")


def test_percent_texts_never_understate():
    assert about_percent_text(0.0401) == "about 5 percent"
    assert about_percent_text(0.04) == "about 4 percent"
    assert about_percent_text(0.0043) == "about 0.5 percent"
    assert about_percent_text(0.00095) == "about 0.1 percent"
    assert about_percent_text(0.0000043) == "less than 0.001 percent"
    assert percent_text(0.000021) == "0.0021 percent"
    assert percent_text(0.123) == "12 percent"
    assert percent_text(math.nan) == "not a number"


def test_checks_round_trip_json():
    checks = [residual_gate(1e-9), equilibrium_gate([0, 0, -1.0], [0, 0, 1.0]), *eigen_gates([1e-9], 0.0, 0, 0),
              *mesh_gates({"min_quality": 0.3, "n_inverted": 0}), stress_peak_gate(1e8, None, 0.01),
              residual_gate(math.nan)]
    for c in checks:
        assert Check.model_validate_json(c.model_dump_json()) == c


def test_defaults_and_input_models_round_trip_json():
    from fea.studies.gates import IncrementRecord, MeshQualitySummary

    d = GateDefaults(residual_pass=1e-9, estimator_effectivity=(0.6, 1.4))
    assert GateDefaults.model_validate_json(d.model_dump_json()) == d
    assert GateDefaults.model_validate_json(DEFAULTS.model_dump_json()) == DEFAULTS
    for m in (IncrementRecord(index=2, load_factor=0.5, iterations=7, converged=False, cutback=True),
              MeshQualitySummary(n_elements=10, min_quality=0.2, n_inverted=0, n_poor=1)):
        assert type(m).model_validate_json(m.model_dump_json()) == m


# ----------------------------------------------------------------------------- added for real results (IG3)
def test_checks_carry_kind_and_unit():
    eq = gates.equilibrium_gate([0.0, 0.0, 1.0], [0.0, 0.0, -1.0])
    assert eq.kind == "gate" and eq.unit == "1"
    assert gates.residual_gate(1e-9).unit == "1"
    thick = gates.mesh_gates(gates.MeshQualitySummary(n_elements=10, min_quality=0.5, n_inverted=0, n_poor=0,
                                                      min_elements_through_thickness=1.0))
    assert next(c for c in thick if c.name == gates.MESH_THICKNESS).unit == "elements"
    fid = gates.fidelity_gate("quick", study_type="static", checks=[eq])
    assert fid.kind == "note" and fid.details["gates_run"] == ["equilibrium"]


def test_fidelity_gate_lists_reasons_for_gates_that_could_not_run():
    ran = [Check(name=n, status="pass", message="ok") for n in DEFAULTS.required_checks["static"] if n != "equilibrium"]
    plain = gates.fidelity_gate("accurate", study_type="static", checks=ran, convergence_meshes=3)
    told = gates.fidelity_gate("accurate", study_type="static", checks=ran, convergence_meshes=3,
                               not_run={"equilibrium": "the result carries no reaction forces",
                                        "mesh_through_thickness": "no wall thickness could be measured",
                                        "energy_balance": "ignored: it ran"})
    assert "Not run: force and moment balance." in plain.message and plain.status == "warn"
    assert ("Not run: force and moment balance (the result carries no reaction forces), elements through the "
            "thickness (no wall thickness could be measured).") in told.message
    assert "ignored" not in told.message and told.status == "warn"
    assert told.details["not_run"] == {"equilibrium": "the result carries no reaction forces",
                                       "mesh_through_thickness": "no wall thickness could be measured"}
    every = [*ran, Check(name="equilibrium", status="pass", message="ok")]
    also = gates.fidelity_gate("accurate", study_type="static", checks=every, convergence_meshes=3,
                               not_run={"mesh_through_thickness": "no wall thickness could be measured"})
    assert ("Every gate for this study type was run. Also not run: elements through the thickness (no wall "
            "thickness could be measured).") in also.message
    assert also.status == "info"  # an optional gate that could not run is stated, not held against the run


def test_mesh_gates_fail_on_undecided_elements_and_warn_on_other_shape_problems():
    q = gates.MeshQualitySummary(n_elements=100, min_quality=0.4, n_inverted=0, n_uncertain=2, n_poor=0)
    bad = next(c for c in gates.mesh_gates(q) if c.name == gates.MESH_VALIDITY)
    assert bad.status == "fail" and "2 element(s) whose Jacobian could not be proven positive" in bad.message
    q = gates.MeshQualitySummary(n_elements=100, min_quality=0.4, n_inverted=0, n_poor=0,
                                 other_problems=["the largest aspect ratio is 31 (limit 20)"])
    shape = next(c for c in gates.mesh_gates(q) if c.name == gates.MESH_QUALITY)
    assert shape.status == "warn" and "aspect ratio is 31" in shape.message


def test_proposed_healing_is_never_worded_as_healing_that_happened():
    proposed = [HealingRecord(operation="proposed:sew", message="would close a 0.2 mm gap", where=[2, 3],
                              max_deviation=2e-4, within_tolerance=False, applied=False),
                HealingRecord(operation="fix small faces", message="would remove a sliver", where=[9],
                              max_deviation=1e-7, applied=False),
                HealingRecord(operation="proposed:merge", message="would merge two faces", where=[4])]  # prefix alone
    waiting = GateCheck(code="healing_needs_approval", severity="fail", passed=False, where=[2, 3],
                        message="healing was not applied: it needs the owner's approval")
    out = geometry_gates(GateReport(passed=False, checks=[waiting]), proposed)
    assert [c.status for c in out] == ["fail", "info"]  # the gate report carries the failure, not the proposal
    assert out[0].details["not_passed"][0]["code"] == "healing_needs_approval"
    note = out[1]
    assert note.message == ("Healing was worked out but not applied: 3 proposed change(s) (fix small faces, merge, sew); "
                            "1 of them would change the part beyond tolerance and wait for the owner's OK. "
                            "The results are for the geometry as read.")
    assert not any("Healing changed" in c.message or "Healing made" in c.message for c in out)
    assert healing_assumptions(proposed) == []  # nothing was changed, so nothing stands in for the part

    # an applied change beyond tolerance: the store only applies it with the owner's approval, and says so
    applied = [HealingRecord(operation="sew", message="closed a 0.2 mm gap", where=[2, 3], max_deviation=2e-4,
                             within_tolerance=False), proposed[1]]
    ok = GateCheck(code="healing_beyond_tolerance", severity="warn", passed=False,
                   message="healing was applied with the owner's approval: 1 change(s) (sew)")
    out = geometry_gates(GateReport(passed=True, checks=[ok]), applied)
    assert [c.status for c in out] == ["warn", "info", "info"]
    assert "The owner approved this change." in out[2].message and "not applied: 1 proposed" in out[1].message
    assert len(healing_assumptions(applied)) == 1
    assert geometry_gates(GateReport(passed=True, checks=[ok]), applied, healing_approved=False)[2].status == "warn"


def test_mesh_verdict_gate_repeats_what_the_owner_must_agree_to():
    fine = gates.mesh_verdict_gate("yes")
    assert (fine.name, fine.status, fine.kind) == ("mesh_verdict", "pass", "gate")
    ask = gates.mesh_verdict_gate("ask_owner", ["The fallback mesher moved the surface by up to 0.12 mm.",
                                                "The geometry failed its check (not_closed); it was accepted."])
    assert ask.status == "warn" and ask.value == 2.0
    assert "needs the owner's agreement on 2 points" in ask.message
    assert "(1) The fallback mesher moved the surface by up to 0.12 mm. (2) The geometry failed its check" in ask.message
    assert ask.details == {"usable": "ask_owner", "ask_owner": ["The fallback mesher moved the surface by up to 0.12 mm.",
                                                                "The geometry failed its check (not_closed); it was accepted."]}
    bad = gates.mesh_verdict_gate("no", verdict="NOT USABLE: 3 elements failed the certified check.")
    assert bad.status == "fail" and "recorded as not usable. NOT USABLE: 3 elements failed" in bad.message
    with pytest.raises(InputError) as err:
        gates.mesh_verdict_gate("maybe")
    assert err.value.code == "bad_mesh_verdict"


LOOSER = "this part passed the geometry check only against limits looser than the default: max_face_area_error=0.05"
USABLE_BUT = f"USABLE, but {LOOSER}. Tell the owner. Every element passed the certified check. 2 warnings to read."


def test_mesh_verdict_that_is_usable_with_a_but_is_a_warning_in_the_verdicts_own_words():
    plain = gates.mesh_verdict_gate("yes", verdict="USABLE: every element passed the certified check.")
    assert plain.status == "pass" and "nothing for the owner to agree to" in plain.message
    assert plain.details == {"usable": "yes", "ask_owner": [], "verdict": "USABLE: every element passed the certified check."}
    but = gates.mesh_verdict_gate("yes", verdict=USABLE_BUT)
    assert but.status == "warn" and "nothing for the owner to agree to" not in but.message
    assert but.message == f"The mesh is recorded as usable, with a reservation. The mesh record says: {USABLE_BUT}"
    assert but.details == {"usable": "yes", "ask_owner": [], "verdict": USABLE_BUT, "caveat": LOOSER}
    assert gates.mesh_verdict_caveat(USABLE_BUT) == LOOSER
    assert gates.mesh_verdict_caveat("usable , BUT the surface is rough.") == "the surface is rough"  # no instruction after it
    for none in ("", "USABLE: every element passed the certified check.", "NOT USABLE: no elements.", "Usable butter."):
        assert gates.mesh_verdict_caveat(none) == ""
    # the other verdicts read as before, whatever their sentence says
    assert gates.mesh_verdict_gate("no", verdict=USABLE_BUT).status == "fail"
    assert gates.mesh_verdict_gate("ask_owner", ["x"], USABLE_BUT).status == "warn"


def test_the_mesh_store_still_words_its_reservation_the_way_the_card_reads_it():
    """If this fails the mesh store changed its sentence: ``mesh_verdict_caveat`` must follow."""
    from fea.commands._meshio import _verdict

    assert _verdict("yes", None, [], ["w1", "w2"], LOOSER) == USABLE_BUT
    assert gates.mesh_verdict_caveat(_verdict("yes", None, [], [], "")) == ""


def test_checks_made_by_the_runners_have_plain_titles():
    assert gates.check_title("rigid_body_restraint") == "Rigid-body restraint"
    assert gates.check_title("film_uncertainty") == "Film coefficient range"
    assert gates.check_title("a_check_nobody_named") == "A check nobody named"  # never a raw identifier
    own = [Check(name="rigid_body_restraint", status="pass", message="held"),
           Check(name="a_check_nobody_named", status="pass", message="fine")]
    text = gates.fidelity_gate("accurate", study_type="static", checks=own).message
    assert "rigid-body restraint" in text and "a check nobody named" in text and "_" not in text


def test_geometry_gate_passes_on_the_details_of_a_check_that_failed():
    report = GateReport(passed=False, checks=[
        GateCheck(code="face_area_mismatch", severity="fail", passed=False, message="face 4 has lost 12 percent of its area",
                  where=[4], value=0.12, limit=0.01, details={"cad_area": 2.0e-4, "read_area": 1.76e-4}),
        GateCheck(code="closed", severity="fail", passed=True, message="closed", details={"open_edges": 0})])
    check = gates.geometry_gates(report)[0]
    assert check.status == "fail" and "face 4 has lost 12 percent of its area" in check.message
    assert check.details["not_passed"] == [{"code": "face_area_mismatch", "severity": "fail", "where": [4], "value": 0.12,
                                            "limit": 0.01, "details": {"cad_area": 2.0e-4, "read_area": 1.76e-4}}]
