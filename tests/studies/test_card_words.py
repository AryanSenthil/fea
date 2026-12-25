"""What the card says in words: a number the physics cannot have is not reported, and no sentence contradicts another.

* a part held at one temperature is not told that its mesh is too coarse;
* where the material has yielded, the peak stress is the yield stress: no elastic band, no "keeps rising";
* a mesh made with a given element size is named by that size, not by a fidelity level;
* "passed 10 of 10 checks" with status WARN says which error band the warning is on.
"""

import dataclasses

import pytest

from fea.core.geometry import BodiesById, FacesById
from fea.core.materials import get_material
from fea.core.results import Check
from fea.core.study import Fixed, FixedTemperature, ForceLoad, MaterialAssignment, MeshRecipe, StudySpec
from fea.core.testing import BOX_FACES, box_mesh
from fea.results.store import load_result, save_result
from fea.studies import evidence
from fea.studies.confidence import build_card, card_markdown, card_text, compare_cards, headline
from fea.studies.errorband import stated_band, temperature_band
from fea.studies.evidence import card_for_result
from fea.studies.gates import fidelity_gate, stress_peak_gate
from fea.studies.run import run_study

STEEL = get_material("steel")
MATERIALS = {1: STEEL}


def faces(*names):
    return FacesById(ids=[BOX_FACES[n] for n in names])


def bar(**more) -> StudySpec:
    return StudySpec(**{"name": "bar", "type": "static", "geometry_id": "geo_1",
                        "materials": [MaterialAssignment(bodies=BodiesById(ids=[1]), material=STEEL)],
                        "supports": [Fixed(faces=faces("x0"))], "loads": [ForceLoad(faces=faces("x1"), vector=(0.0, 0.0, -100.0))], **more})


def check(card, name):
    return next(c for c in card.checks if c.name == name)


# ----------------------------------------------------------------------------- a part at one temperature
def test_a_part_held_at_one_temperature_is_not_told_that_its_mesh_is_too_coarse():
    spec = StudySpec(name="held", type="thermal", materials=[MaterialAssignment(bodies=BodiesById(ids=[1]), material=STEEL)],
                     thermal=[FixedTemperature(faces=faces("x0"), temperature=363.15)])
    mesh = box_mesh((0.1, 0.01, 0.01), (10, 1, 1))
    result = run_study(mesh, spec, MATERIALS, backend="inhouse")
    span = float(result.steps[-1].node_fields["temperature"].max() - result.steps[-1].node_fields["temperature"].min())
    assert span < 1e-9  # 90 degC everywhere: what is left between the nodes is rounding
    card = result.confidence
    band = check(card, "error_band.temperature")
    assert band.status == "pass" and "too coarse" not in card_text(card)  # was: a warning, "38 percent ... the mesh is too coarse"
    assert "no heat flows, so the part is at one temperature on any mesh" in band.message and "energy-norm error" not in band.message
    assert card.error_band["temperature"] == pytest.approx(1e-9) and check(card, "thermal_balance").message.startswith("No heat flows in or out.")
    # heat that really flows keeps its estimate
    flowing = temperature_band(0.38, 20.0, 363.15)
    assert flowing.warnings and "too coarse" in flowing.warnings[0]
    assert not temperature_band(0.38, 1.2e-11, 363.15, no_flow=True).warnings


# ----------------------------------------------------------------------------- yielded material
@pytest.fixture(scope="module")
def beam():
    mesh = box_mesh((0.2, 0.02, 0.02), (12, 3, 3))
    return mesh, bar(), run_study(mesh, bar(), MATERIALS, backend="inhouse", confidence=False)


def test_a_peak_read_at_the_integration_points_of_yielded_material_is_the_yield_stress(beam, tmp_path):
    """A stored result as the results engine writes it for yielded material: the headline peak from the integration points."""
    from fea.core.workspace import Workspace

    mesh, spec, result = beam
    elastic = card_for_result(mesh, spec, MATERIALS, result)
    assert "keeps rising as the mesh is refined" in check(elastic, "stress_peak").message  # the rim of the support, as ever
    yielded = dataclasses.replace(result, summary={**result.summary, "peak_stress_source": "integration_points",
                                                   "max_von_mises": 250.2e6, "max_plastic_strain": 0.0042})
    ws = Workspace(tmp_path)
    stored = load_result(ws, save_result(ws, yielded, mesh, result_id="res_yielded"))
    assert stored.summary["peak_stress_source"] == "integration_points"
    card = card_for_result(mesh, spec, MATERIALS, stored)
    peak = check(card, "stress_peak")
    assert peak.status == "pass" and peak.value is None
    assert peak.message.startswith("Peak von Mises stress 250.2 MPa is at the yield stress of the material: the material has yielded there")
    assert "Judge the part by the plastic strain (largest 0.42 percent)" in peak.message
    assert "keeps rising" not in card_text(card) and "does not settle" not in card_text(card) and "Refine the mesh" not in card_text(card)
    assert card.error_band["stress"] is None
    assert card.error_band_method["stress"].startswith("unknown: the material has yielded at the peak, so the peak stress is the yield stress")
    assert "judge the mesh by the plastic strain" in card.error_band_method["stress"]
    assert peak.details["peak_stress_source"] == "integration_points" and peak.details["peak"] == 250.2e6
    # the estimate of one mesh is for elastic material: the plastic strain adds to the displacement and is not in it
    assert card.error_band["displacement"] is None and "the material has yielded" in card.error_band_method["displacement"]
    # a coarser result does not give the yield stress a band either: it is the same on every mesh
    coarse = run_study(box_mesh((0.2, 0.02, 0.02), (6, 2, 2)), spec, MATERIALS, backend="inhouse", confidence=False)
    coarse = dataclasses.replace(coarse, summary={**coarse.summary, "peak_stress_source": "integration_points", "max_von_mises": 250.3e6})
    series = card_for_result(mesh, spec, MATERIALS, stored, earlier={"res_coarse": coarse})
    assert series.error_band["stress"] is None and "2-mesh" in series.error_band_method["displacement"]
    # a peak read at the nodes is judged as before
    nodes = dataclasses.replace(result, summary={**result.summary, "peak_stress_source": "nodes"})
    assert check(card_for_result(mesh, spec, MATERIALS, nodes), "stress_peak").message == check(elastic, "stress_peak").message


def test_the_gate_for_a_peak_at_yield():
    plain = stress_peak_gate(250e6, {"face": 3}, 0.4, at_yield=True)
    assert plain.status == "pass" and "plastic strain," in plain.message and "depends on the mesh" not in plain.message
    corner = stress_peak_gate(250e6, None, None, "sharp re-entrant edge between faces 6 and 9", at_yield=True, plastic_strain=0.031)
    assert corner.status == "pass" and "keeps rising" not in corner.message
    assert corner.message.endswith("The peak sits where no mesh gives a converged value (sharp re-entrant edge between faces 6 and 9), "
                                   "so the plastic strain there depends on the mesh.")
    assert "(largest 3.1 percent)" in corner.message


# ----------------------------------------------------------------------------- a mesh made with a given size
def test_a_mesh_made_with_a_given_size_is_named_by_the_size_not_by_a_level(beam, monkeypatch):
    mesh, spec, result = beam
    by_level = card_for_result(mesh, spec, MATERIALS, result)
    assert " at accurate fidelity; " in headline(by_level) and check(by_level, "fidelity").message.startswith("Run at accurate fidelity, the owner's setting: ")
    sized = spec.model_copy(update={"mesh": MeshRecipe(size=0.008)})  # a coarse size is not "accurate"
    card = card_for_result(mesh, sized, MATERIALS, result)
    assert card.fidelity == "accurate"  # the level still picks the limits; the words no longer claim it
    said = check(card, "fidelity")
    assert said.message.startswith("Run on the 8 mm mesh, the owner's setting: one mesh with an error estimate") and said.details["mesh"] == "8 mm mesh"
    # the mesh is named with the checks, and the warnings follow a comma (was: "... with 2 warnings on the 8 mm mesh; ")
    assert " checks on the 8 mm mesh, with " in headline(card) and " on the 8 mm mesh; " not in headline(card)
    assert card_markdown(card).startswith("**WARNING** on the 8 mm mesh. ")
    for text in (headline(card), said.message, card_markdown(card).splitlines()[0], *(c.message for c in card.checks if c.kind == "error_band")):
        assert "accurate" not in text.lower(), text
    assert [c.status for c in card.checks] == [c.status for c in by_level.checks]  # the grades are the same
    assert compare_cards(by_level, card, labels=("first", "second")).summary[0] == "first ran at accurate fidelity, second on the 8 mm mesh."
    # the size that the mesh itself was made with counts, whatever the study says
    made = dataclasses.replace(mesh, meta={**mesh.meta, "recipe": {"fidelity": "accurate", "size": 0.003}})
    assert " checks on the 3 mm mesh, with " in headline(card_for_result(made, sized, MATERIALS, result))
    level = dataclasses.replace(mesh, meta={**mesh.meta, "recipe": {"fidelity": "quick", "size": None}})
    assert evidence.mesh_words(level, sized) == ("", "")
    # a mesh that did not reach its size: the name says that the size was asked for, and the sentence is on the card
    from fea.mesh import size_check

    monkeypatch.setattr(size_check, "size_missed", lambda meta, model: size_check.SizeMissed("The element size of 3 mm was not reached: the elements are about 1 mm.", False))
    card = card_for_result(made, sized, MATERIALS, result)
    assert " checks on the mesh asked for at 3 mm, with " in headline(card)
    assert check(card, "fidelity").message.endswith("The element size of 3 mm was not reached: the elements are about 1 mm.")


def test_the_fidelity_statement_with_a_mesh_name():
    gates = [Check(name="solver_residual", status="pass", message="ok")]
    named = fidelity_gate("accurate", study_type="static", checks=gates, mesh="3 mm mesh")
    level = fidelity_gate("accurate", study_type="static", checks=gates)
    assert named.status == level.status == "warn" and named.value == level.value
    assert "Full evidence needs a converged mesh and every gate, but gates are missing" in named.message and "Accurate fidelity" not in named.message
    assert "Accurate fidelity promises a converged mesh and every gate, but gates are missing" in level.message
    assert "not compared with a result on another mesh" in level.message and "no result on another mesh" not in level.message + named.message
    quick = fidelity_gate("quick", mesh="2.5 mm mesh")
    assert "Quick fidelity" not in quick.message and "The element size is the owner's own" in quick.message
    wide = build_card(fidelity="accurate", checks=gates, error_bands=[stated_band("stress", 0.15)], mesh="3 mm mesh")
    assert "This is wider than the target of 5.0 percent." in check(wide, "error_band.stress").message
    assert "This is wider than the accurate target of 5.0 percent." in check(build_card(
        fidelity="accurate", checks=gates, error_bands=[stated_band("stress", 0.15)]), "error_band.stress").message


# ----------------------------------------------------------------------------- status and warnings agree
def test_a_warning_on_an_error_band_alone_is_said_in_the_first_sentence():
    fid = Check(name="fidelity", status="info", message="Run at the owner's setting with a convergence study.")
    gates = [fid, *(Check(name=f"gate_{i}", status="pass", message=f"Gate {i} passed.") for i in range(10))]
    card = build_card(fidelity="accurate", checks=gates, error_bands=[stated_band("stress", 0.15), stated_band("displacement", 0.01)])
    assert card.status == "warn"  # the stress band is wider than the target; every check passed
    text = card_text(card)
    assert text.startswith("Status: WARN. Passed 10 of 10 checks with a warning on the stress band at accurate fidelity; stress within about 15 percent")
    assert "Warnings: none among the checks; see the error bands." in text and "Warnings: none." not in text
    two = build_card(fidelity="accurate", checks=gates, error_bands=[stated_band("stress", 0.15), stated_band("displacement", 0.2)])
    assert headline(two).startswith("Passed 10 of 10 checks with warnings on 2 error bands at accurate fidelity; ")
    clean = build_card(fidelity="accurate", checks=gates, error_bands=[stated_band("stress", 0.02)])
    assert clean.status == "pass" and headline(clean).startswith("Passed 10 of 10 checks at accurate fidelity; ") and "Warnings: none." in card_text(clean)
    warned = build_card(fidelity="accurate", checks=[*gates, Check(name="mesh_quality", status="warn", message="Poor elements.")],
                        error_bands=[stated_band("stress", 0.15)])
    assert headline(warned).startswith("Passed 10 of 11 checks with 1 warning at accurate fidelity; ")  # a check warns: as before


def test_a_warning_is_not_said_to_be_on_the_mesh():
    """Was: 'Passed 10 of 11 checks with 1 warning on the mesh asked for at 10 mm', which reads as a warning about the mesh."""
    gates = [Check(name=f"gate_{i}", status="pass", message=f"Gate {i} passed.") for i in range(10)]
    poor = Check(name="mesh_quality", status="warn", message="Poor elements.")
    fine, wide = [stated_band("stress", 0.02)], [stated_band("stress", 0.15)]

    def said(checks, bands, mesh="mesh asked for at 10 mm"):
        fid = Check(name="fidelity", status="info", message="Run at the owner's setting with a convergence study.", details={"mesh": mesh})
        return headline(build_card(fidelity="accurate", checks=[fid, *checks], error_bands=bands, mesh=mesh))

    assert said([*gates, poor], fine).startswith("Passed 10 of 11 checks on the mesh asked for at 10 mm, with 1 warning; stress within about 2 percent; ")
    assert "warning on the mesh" not in said([*gates, poor], fine) and "warnings on the mesh" not in said([*gates, poor, poor.model_copy(update={"name": "x"})], fine)
    assert said(gates, fine).startswith("Passed 10 of 10 checks on the mesh asked for at 10 mm; ")
    assert said(gates, wide, "3 mm mesh").startswith("Passed 10 of 10 checks on the 3 mm mesh, with a warning on the stress band; ")
    broken = Check(name="stress_peak", status="fail", message="Singular.")
    assert said([*gates, broken], fine, "3 mm mesh").startswith("Failed 1 of 11 checks (peak stress) on the 3 mm mesh; ")
    assert said([*gates, broken, poor], fine, "3 mm mesh").startswith("Failed 1 of 12 checks (peak stress) on the 3 mm mesh, with 1 warning; ")
    # a run named by its level reads as it did
    assert said([*gates, poor], fine, "").startswith("Passed 10 of 11 checks with 1 warning at accurate fidelity; ")
    assert said([*gates, broken, poor], fine, "").startswith("Failed 1 of 12 checks (peak stress) with 1 warning at accurate fidelity; ")


# ----------------------------------------------------------------------------- the solver's own target
def test_a_note_of_the_linear_solver_names_its_own_target_and_the_tolerance_of_the_study():
    """The solver writes both numbers itself (was: "is above tol = 1e-11", put right by the runner in one line of a run only)."""
    from fea.solvers.api import REFINED_TOL_MARGIN, _refined_aim_note

    said = _refined_aim_note("cudss", 1e-10)
    assert said == "cudss: its own loop aims at 0.1 times the tolerance asked for, which is 1e-10 (the solver.tolerance of a study)"
    assert REFINED_TOL_MARGIN == 0.1 and " tol" not in said.replace(" tolerance", "")
