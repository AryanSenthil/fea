"""Settings and silent defaults on the confidence card: each one is used, or the card says that it was not."""

import dataclasses
import importlib.util
import sys
from types import SimpleNamespace

import numpy as np
import pytest

from fea.core.geometry import BodiesById, FacesById
from fea.core.materials import get_material
from fea.core.study import (
    Contact,
    Convection,
    Fixed,
    FixedTemperature,
    ForceLoad,
    HeatFlow,
    MaterialAssignment,
    ModalOptions,
    SolverOptions,
    StudySpec,
    TemperatureChange,
)
from fea.core.testing import BOX_FACES, box_mesh
from fea.fem import error
from fea.results import singular
from fea.studies.confidence import card_text, headline
from fea.studies.evidence import mesh_evidence, setup_notes
from fea.studies.gates import DEFAULTS, GateDefaults
from fea.studies.inhouse import solver_check
from fea.studies.run import run_study

STEEL, ALU = get_material("steel"), get_material("aluminum_6061_t6")
OFF = SolverOptions(extra={"error_estimate": False})


def faces(*names):
    return FacesById(ids=[BOX_FACES[n] for n in names])


def study(kind="static", bodies=((1, STEEL),), **more) -> StudySpec:
    parts = {
        "static": {"supports": [Fixed(faces=faces("x0"))], "loads": [ForceLoad(faces=faces("x1"), vector=(0.0, 0.0, -100.0))]},
        "modal": {"supports": [Fixed(faces=faces("x0"))], "modal": ModalOptions(n_modes=1)},
        "thermal": {"thermal": [FixedTemperature(faces=faces("x0"), temperature=373.15),
                                Convection(faces=faces("x1"), coefficient=50.0, ambient_temperature=300.0)]},
        "thermal_stress": {"supports": [Fixed(faces=faces("x0"))], "thermal": [FixedTemperature(faces=faces("x0"), temperature=373.15)]},
    }[kind]
    return StudySpec(**{"name": "bar", "type": kind,
                        "materials": [MaterialAssignment(bodies=BodiesById(ids=[b]), material=m) for b, m in bodies], **parts, **more})


def two_bodies():
    """A bar of two bodies that share the nodes of the face between them, at x = 0.1 m."""
    mesh = box_mesh((0.2, 0.02, 0.02), (8, 2, 2))
    body = np.where(mesh.nodes[mesh.tets[:, :4]].mean(axis=1)[:, 0] > 0.1, 2, 1).astype(np.int32)
    return dataclasses.replace(mesh, tet_body=body)


def by_name(card):
    return {c.name: c for c in card.checks}


# ----------------------------------------------------------------------------- the residual limits of in-house runs
def solves(*rows):
    """The records of linear solves: (relative residual, what it was accepted on)."""
    records = [{"residual": r, "backward_error": 1e-16, "accepted_by": how, "converged": bool(how), "notes": []} for r, how in rows]
    return SimpleNamespace(records=records, main={"backend": "cholmod", "precision": "fp64", "fallback_from": None})


def test_the_residual_limits_grade_an_in_house_solve():
    fine = solver_check(solves((4e-11, ["relative_residual"])))
    assert fine.status == "pass" and fine.value == 4e-11 and fine.limit == DEFAULTS.residual_pass
    loose = solves((10 * DEFAULTS.residual_pass, ["relative_residual"]))  # a run with a loose solver.tolerance
    said = solver_check(loose).message
    assert solver_check(loose).status == "warn" and "the card's limit of 1e-08 the solve is only loosely converged" in said
    # one message must not say "was accepted" and "did not converge": the solver met the study's tolerance, the card's limit is stricter
    far = solver_check(solves((1e-3, ["relative_residual"])))
    assert far.status == "fail" and far.value == 1e-3 and far.limit == DEFAULTS.residual_pass
    for text in (said, far.message):
        assert "was accepted" not in text and "did not converge" not in text and "solver.tolerance" in text
    assert "the solve is not converged" in far.message and "relative residual 1.0e-03" in far.message
    # the limits do something when edited: this is what the card ignored
    assert solver_check(solves((4e-11, ["relative_residual"])), defaults=GateDefaults(residual_pass=1e-12)).status == "warn"
    assert solver_check(loose, defaults=GateDefaults(residual_pass=1e-3, residual_fail=1e-2)).status == "pass"
    assert solver_check(solves((1e-3, ["relative_residual"]))).status == "fail"


def test_a_solve_accepted_on_its_backward_error_says_that_the_limit_was_not_used():
    stiff = solves((5e-7, ["backward_error"]))
    check = solver_check(stiff)
    assert check.status == "pass" and check.limit is None and check.value == 1e-16
    assert "accepted on the backward error" in check.message and "that limit was not used for it" in check.message
    mixed = solver_check(solves((4e-11, ["relative_residual"]), (5e-7, ["backward_error"])))
    assert mixed.status == "pass" and mixed.value == 4e-11 and "1 of 2 solves" in mixed.message
    within = solver_check(solves((2e-10, ["backward_error"])))  # below the limit all the same: nothing to explain
    assert within.value == 2e-10 and "not used" not in within.message
    assert solver_check(solves((5e-3, []))).status == "fail"


def test_the_card_of_a_run_grades_its_residual(monkeypatch):
    from fea.studies import gates

    mesh = box_mesh((0.2, 0.02, 0.02), (8, 2, 2))
    monkeypatch.setattr(gates, "DEFAULTS", GateDefaults(residual_pass=1e-30, residual_fail=1.0))
    card = run_study(mesh, study(), {1: STEEL}, backend="inhouse").confidence
    check = by_name(card)["solver_residual"]
    assert check.limit == 1e-30 and (check.status == "warn" or "was not used" in check.message)


# ----------------------------------------------------------------------------- poor elements and the sharp angle
def test_the_limit_for_poor_elements_is_the_mesh_report_s_and_a_number_recounts():
    from fea.mesh.quality import QualityThresholds

    mesh = box_mesh((0.2, 0.02, 0.02), (8, 2, 2))
    own = mesh_evidence(mesh, defaults=GateDefaults())
    assert own.summary.poor_below == QualityThresholds().poor_scaled_jacobian and own.summary.n_poor == 128  # flat cells, worst 0.18
    for limit, n in ((0.1, 0), (0.99, mesh.n_tets)):
        edited = mesh_evidence(mesh, defaults=GateDefaults(poor_quality=limit))
        assert (edited.summary.poor_below, edited.summary.n_poor) == (limit, n)
    assert GateDefaults().poor_quality is None  # one number, in the mesh report


def test_there_is_one_sharp_angle(monkeypatch):
    """A fresh copy of the module takes its angle from the error estimator, whatever that is set to."""
    assert singular.SHARP_EDGE_ANGLE_DEG == error.SHARP_EDGE_ANGLE_DEG
    monkeypatch.setattr(error, "SHARP_EDGE_ANGLE_DEG", 47.0)
    spec = importlib.util.spec_from_file_location("singular_again", singular.__file__)
    again = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, "singular_again", again)  # its dataclasses look their module up
    spec.loader.exec_module(again)
    assert again.SHARP_EDGE_ANGLE_DEG == 47.0


# ----------------------------------------------------------------------------- error_estimate = false
@pytest.mark.parametrize("backend", ["inhouse", pytest.param("ccx", marks=pytest.mark.ccx)])
def test_the_error_estimate_can_be_switched_off(backend):
    mesh = box_mesh((0.2, 0.02, 0.02), (8, 2, 2))
    on = run_study(mesh, study(), {1: STEEL}, backend=backend).confidence
    off = run_study(mesh, study(solver=OFF), {1: STEEL}, backend=backend).confidence
    assert on.error_band["displacement"] is not None
    assert off.error_band["displacement"] is None and off.error_band["stress"] is None
    assert "switches the error estimate off" in off.error_band_method["displacement"]
    assert "setting_not_used" not in by_name(off)


def test_the_switch_says_when_a_study_has_nothing_for_it_to_switch():
    mesh = box_mesh((0.2, 0.02, 0.02), (8, 2, 2))
    card = run_study(mesh, study("modal", solver=OFF), {1: STEEL}, backend="inhouse").confidence
    note = by_name(card)["setting_not_used"]
    assert note.status == "info" and "error_estimate = false was not used" in note.message and "modal study" in note.message
    assert card.error_band["frequency"] is not None
    assert "setting_not_used" not in by_name(run_study(mesh, study("modal"), {1: STEEL}, backend="inhouse").confidence)


# ----------------------------------------------------------------------------- a prescribed highest temperature
def test_a_prescribed_highest_temperature_is_said_to_be_one():
    mesh = box_mesh((0.2, 0.02, 0.02), (8, 2, 2))
    card = run_study(mesh, study("thermal"), {1: STEEL}, backend="inhouse").confidence
    band = by_name(card)["error_band.temperature"]
    assert "The highest temperature, 100 degC, is prescribed by the study, so it has no error" in band.message
    assert "where it is not prescribed" in headline(card)
    assert "bend" not in card_text(card).lower()


def test_a_highest_temperature_the_run_worked_out_keeps_its_band():
    mesh = box_mesh((0.2, 0.02, 0.02), (8, 2, 2))
    heated = study("thermal", thermal=[FixedTemperature(faces=faces("x0"), temperature=300.0), HeatFlow(faces=faces("x1"), power=5.0)])
    card = run_study(mesh, heated, {1: STEEL}, backend="inhouse").confidence
    assert card.error_band["temperature"] is not None and "on the highest temperature" in card.error_band_method["temperature"]
    assert "prescribed" not in headline(card)


# ----------------------------------------------------------------------------- silent defaults that decide the answer
def test_touching_bodies_without_a_contact_are_said_to_be_glued():
    mesh = two_bodies()
    materials = {1: STEEL, 2: STEEL}
    pair = ((1, STEEL), (2, STEEL))
    card = run_study(mesh, study(bodies=pair), materials, backend="inhouse").confidence
    note = by_name(card)["touching_bodies"]
    assert note.status == "info" and note.details["pairs"] == [[1, 2]]
    assert "Bodies 1 and 2 touch and the study gives no contact" in note.message and "glued" in note.message
    assert note.message in card_text(card)
    heat, = setup_notes(mesh, study("thermal", bodies=pair), materials)
    assert "without any resistance" in heat.message and "stiff" not in heat.message and "glued" not in heat.message
    assert setup_notes(box_mesh((0.2, 0.02, 0.02), (8, 2, 2)), study(), {1: STEEL}) == []  # one body: nothing to say


def test_a_contact_the_owner_gave_is_not_called_a_default():
    """The mesh lists a shared face under one of its two CAD faces only: naming either side is naming the pair."""
    mesh = two_bodies()
    shared = np.flatnonzero(np.isclose(mesh.nodes[mesh.tris[:, :3], 0], 0.2).all(axis=1))
    given = study(bodies=((1, STEEL), (2, STEEL)), contacts=[Contact(kind="bonded", faces_a=FacesById(ids=[99]), faces_b=faces("x1"))])
    assert len(shared) and setup_notes(mesh, given, {1: STEEL, 2: STEEL}) == []


def test_several_materials_with_thermal_strain_name_the_stress_free_temperature():
    mesh = two_bodies()
    pair, materials = ((1, STEEL), (2, ALU)), {1: STEEL, 2: ALU}
    card = run_study(mesh, study("thermal_stress", bodies=pair), materials, backend="inhouse").confidence
    note = by_name(card)["stress_free_temperature"]
    assert note.status == "info" and "20 degC (the default)" in note.message and "soldered" in note.message and "reference_temperature" in note.message
    solder = {c.name: c for c in setup_notes(mesh, study("thermal_stress", bodies=pair, reference_temperature=473.15), materials)}
    assert "200 degC," in solder["stress_free_temperature"].message and "default" not in solder["stress_free_temperature"].message
    warmed = study(bodies=pair, loads=[TemperatureChange(bodies=BodiesById(ids=[1, 2]), delta=50.0)])  # a static study can strain so, too
    assert "stress_free_temperature" in {c.name for c in setup_notes(mesh, warmed, materials)}
    for spec, mats in ((study("thermal_stress", bodies=((1, STEEL), (2, STEEL))), {1: STEEL, 2: STEEL}), (study(bodies=pair), materials),
                       (study("thermal", bodies=pair), materials)):
        assert "stress_free_temperature" not in {c.name for c in setup_notes(mesh, spec, mats)}


def test_the_notes_do_not_count_as_checks():
    mesh = two_bodies()
    card = run_study(mesh, study(bodies=((1, STEEL), (2, STEEL))), {1: STEEL, 2: STEEL}, backend="inhouse").confidence
    assert "bodies that touch" not in by_name(card)["fidelity"].message.lower()
