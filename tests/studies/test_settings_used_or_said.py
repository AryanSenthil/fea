"""A setting a study gives is used and stated as the owner's, or the result names it as not used, on the card as well.

Every case runs a small real study; what is said is checked against what ran."""

from __future__ import annotations

import re
import sys
from dataclasses import replace
from types import SimpleNamespace

import pytest
from test_assumptions_run import ALU, F, bar, make, meshed, model, said

from fea.core.geometry import GateCheck, GateReport
from fea.core.materials import get_material
from fea.core.results import Provenance, ResultSet
from fea.core.study import (
    Convection,
    FixedTemperature,
    ForceLoad,
    Frictionless,
    HeatFlow,
    LocalSize,
    MeshRecipe,
    PointSize,
    PressureLoad,
    SolverOptions,
    TransientOptions,
)
from fea.core.testing import box_mesh
from fea.studies.assumptions import (
    collect_assumptions,
    given_options,
    mesh_settings_not_used,
    settings_not_used,
)
from fea.studies.describe import diff_studies
from fea.studies.run import run_study, supported

HELD = FixedTemperature(faces=F(1), temperature="60 degC")
CLEAN = GateReport(passed=True, checks=[GateCheck(code="closed", severity="fail", passed=True, message="closed")])


def inhouse(**options) -> SolverOptions:
    return SolverOptions(**{"backend": "inhouse", "device": "cpu", **options})


def run(study, mesh=None, **more):
    return run_study(bar() if mesh is None else mesh, study, {1: ALU}, **more)


def unused(result) -> dict[str, str]:
    """What the result names as not used; the check, the provenance and the notes must agree on it."""
    found = [c for c in result.checks if c.name == "settings_not_used"]
    settings = result.provenance.settings_not_used
    assert len(found) == bool(settings)
    for check in found:
        assert check.status == "warn" and check.kind == "note" and check.details["settings"] == settings
        assert all(name in check.message and why in check.message for name, why in settings.items())
        assert all(sum(note.startswith(f"{name} was given and not used: ") for note in result.provenance.notes) == 1 for name in settings)
    if result.confidence is not None:
        assert sum(c.name == "settings_not_used" for c in result.confidence.checks) == len(found)
    return settings


# ------------------------------------------------------------------------------------------ what ran, and what was not used
def test_a_linear_result_says_what_ran_and_names_what_did_not():
    study = make("static", solver=inhouse(tolerance=1e-8, extra={"nl_growth_factor": 2.0, "smal_system_dofs": 0}), modal={"n_modes": 4},
                 transient=TransientOptions(duration=1.0))
    result = run(study)
    assert "The equations were solved by SuperLU (direct) on the CPU in FP64, to a relative residual of" in said(result.assumptions, "solver")
    assert "a solve on the GPU uses mixed precision" not in said(result.assumptions)  # what would be, for a run that is known
    names = unused(result)
    assert set(names) == {"solver.tolerance = 1e-08", "solver.extra['nl_growth_factor'] = 2.0", "solver.extra['smal_system_dofs'] = 0", "modal.n_modes = 4",
                          "transient (duration 1 s)"}
    assert names["solver.extra['smal_system_dofs'] = 0"] == "no part of the program reads it"
    for name in names:
        assert name.split(" = ")[0].split(" (")[0] in said(result.assumptions, "solver"), name
    assert result.confidence.status == "warn"


@pytest.mark.parametrize("kind, options", [
    ("static", {}), ("modal", {"loads": []}), ("buckling", {"loads": [ForceLoad(faces=F(2), vector=(-100, 0, 0))]}), ("nonlinear_static", {}),
    ("thermal", {"loads": [], "supports": [], "thermal": [HELD]}), ("thermal_stress", {"thermal": [HELD]}),
    ("dynamic", {"loads": [ForceLoad(faces=F(2), vector=(0, 0, -10))], "transient": TransientOptions(duration=2.0e-6, scheme="explicit")}),
])
def test_a_study_that_gives_nothing_unused_has_no_such_warning(kind, options):
    result = run(make(kind, solver=inhouse(), **options))
    assert unused(result) == {} and "not used" not in said(result.assumptions).replace("(the default) was not used", "").replace("given in the study is not used", "")


def test_an_option_of_a_linear_run_that_decided_nothing_is_named():
    names = unused(run(make("static", solver=inhouse(linear_solver="mumps", extra={"small_system_dofs": 0}))))
    assert names == {"solver.extra['small_system_dofs'] = 0": "solver.linear_solver = 'mumps' names the solver"}
    assert unused(run(make("static", solver=inhouse(extra={"small_system_dofs": 7000})))) == {}


def test_options_that_have_no_effect_in_a_heat_study_are_named():
    steady = make("thermal", loads=[], supports=[], thermal=[HELD, HeatFlow(faces=F(2), power=1.0)], thermal_options={"initial_temperature": "50 degC"},
                  reference_temperature="40 degC", solver=inhouse())
    names = unused(run(steady))
    assert set(names) == {"thermal_options.initial_temperature = 323.15", "reference_temperature = 40 °C"}
    # neither changes the answer
    plain = steady.model_copy(update={"thermal_options": type(steady.thermal_options)(), "reference_temperature": 293.15})
    a, b = (run(s, confidence=False).steps[0].node_fields["temperature"] for s in (steady, plain))
    assert (a == b).all()
    timed = steady.model_copy(update={"thermal_options": type(steady.thermal_options)(transient=True, initial_temperature=323.15),
                                      "transient": TransientOptions(duration=10.0, initial_increment=1.0), "reference_temperature": 293.15})
    assert unused(run(timed)) == {}


def test_a_run_that_stops_early_names_them_too():
    from fea.core.errors import SolverError

    steel = get_material("steel")
    study = make("nonlinear_static", loads=[ForceLoad(faces=F(2), vector=(4.0e5, 0, 0))], solver=inhouse(tolerance=1e-8))
    with pytest.raises(SolverError) as caught:
        run_study(bar(), study, {1: steel.model_copy(update={"plastic_curve": [(2.5e8, 0.0), (3.0e8, 0.2)]})})
    assert set(unused(caught.value.partial)) == {"solver.tolerance = 1e-08"}


# ------------------------------------------------------------------------------------------ mesh settings
def test_each_mesh_setting_that_the_mesh_was_not_made_with_is_named():
    mesh, _ = meshed(MeshRecipe(fidelity="quick", elements_per_circle=24))
    asked = MeshRecipe(fidelity="quick", size="3 mm", elements_per_circle=12, curved=False, extra={"wall_thickness": "10 mm"}, threads=2,
                       refinements=[LocalSize(faces=F(1), size="1 mm")], point_sizes=[PointSize(point=(0, 0, 0), size="1 mm")])
    names = unused(run(make("static", mesh=asked, solver=inhouse()), mesh))
    assert names == {
        "mesh.size = 3 mm": "the mesh of this run was made without one",
        "mesh.elements_per_circle = 12": "the mesh of this run was made with 24",
        "mesh.curved = False": "the mesh of this run was made with True",
        "mesh.refinements (1)": "the mesh of this run was made without these sizes on faces",
        "mesh.point_sizes (1)": "the mesh of this run was made without these sizes around points",
        "mesh.extra['wall_thickness'] = '10 mm'": "the mesh of this run was made without it"}
    same, _ = meshed(asked)
    assert unused(run(make("static", mesh=asked, solver=inhouse()), same)) == {}
    assert mesh_settings_not_used(asked, {}) == {}  # a mesh without a record says nothing either way


def test_a_caller_that_put_the_recipe_of_the_mesh_in_the_study_can_give_the_settings_as_written():
    mesh, _ = meshed(MeshRecipe(fidelity="quick"))
    study = make("static", mesh=MeshRecipe(fidelity="quick"), solver=inhouse())
    assert unused(run(study, mesh)) == {}
    result = run(study, mesh, mesh_asked=MeshRecipe(size="3 mm"))
    assert set(unused(result)) == {"mesh.size = 3 mm"}
    assert "mesh.size = 3 mm (the mesh of this run was made without one)" in said(result.assumptions, "mesh")


# ------------------------------------------------------------------------------------------ one owner row for each setting used
NEWTON = {"initial_increment": 0.5, "min_increment": 1e-4, "max_increment": 0.5, "max_increments": 60, "residual_tolerance": 1e-4, "correction_tolerance": 1e-3,
          "max_iterations": 17}


@pytest.mark.parametrize("kind, given, rows, gone", [
    ("nonlinear_static", {"nonlinear": NEWTON}, [
        "The first increment is 0.5 of the step (as given).", "Increments may be cut back to 0.0001 of the step (as given).",
        "The largest increment is 0.5 of the step (as given).", "At most 60 increments are taken (as given).",
        "Each increment is converged until the force residual is below 0.0001 (as given).",
        "Each increment is converged until the last displacement correction is below 0.001 (as given).",
        "At most 17 iterations are allowed in one increment (as given)."],
     ["first increment is 0.1", "cut back to 1e-06", "At most 500", "(none given)"]),
    ("nonlinear_static", {"nonlinear": {"plasticity": False, "large_deformation": False}}, [
        "The material stays linear elastic at any stress: plasticity is switched off.",
        "Displacements and rotations are small (large deformation is off)."], []),
    ("nonlinear_static", {"solver": inhouse(extra={"nl_max_iterations": 17, "nl_growth_factor": 1.4})}, [
        "At most 17 iterations are allowed in one increment (as given by solver.extra['nl_max_iterations']).",
        "solver.extra['nl_growth_factor'] is 1.4 (as given; "], []),
    ("static", {"solver": inhouse(integration="full", precision="double", linear_solver="mumps")}, [
        "Element integration is 'full' (as given).", "The precision setting is 'double' (as given).", "The linear solver is 'mumps' (as given)."],
     ["'standard' (the default)", "'mixed'", "chosen automatically (the default), by"]),
    ("modal", {"loads": [], "modal": {"n_modes": 3, "min_frequency": 10.0, "max_frequency": 1.0e5}}, [
        "The first 3 modes are computed (as given); higher modes are not reported.", "Modes above 100 kHz are left out (as given).",
        "Modes below 10 Hz are left out (as given)."], ["No highest frequency", "The first 10 modes"]),
    ("buckling", {"loads": [ForceLoad(faces=F(2), vector=(-100, 0, 0))], "buckling": {"n_modes": 2, "accuracy": 1e-11}}, [
        "The first 2 buckling modes are computed (as given).", "Buckling factors are solved to a relative accuracy of 1e-11 (as given)."], ["(the default); higher"]),
    ("thermal", {"loads": [], "supports": [], "thermal": [HELD], "thermal_options": {"transient": True, "initial_temperature": "50 degC"},
                 "transient": TransientOptions(duration=10.0, initial_increment=1.0, output_interval=2.0)}, [
        "The first time increment is 1 s (as given).", "Results are written every 2 s (as given).", "The initial temperature is a uniform 50 °C (as given)."],
     ["(none given)", "no output interval given"]),
    ("thermal_stress", {"thermal": [HELD], "reference_temperature": "50 degC", "solver": inhouse(extra={"error_estimate": False})}, [
        "The stress-free reference temperature is 50 °C (as given); thermal strain is measured from it.",
        "solver.extra['error_estimate'] is False (as given; True by default)."], ["20 °C (the default)"]),
    ("dynamic", {"loads": [ForceLoad(faces=F(2), vector=(0, 0, -10))], "solver": inhouse(precision="double", extra={"explicit_dt_safety": 0.8}),
                 "transient": TransientOptions(duration=2.0e-6, scheme="explicit", output_interval=5.0e-7, rayleigh_alpha=3.0)}, [
        "Time integration is explicit (as given).", "Results are written every 0.5 µs (as given).", "Mass-proportional damping (Rayleigh alpha) is 3 1/s (as given).",
        "Everything is computed in double precision.", "solver.extra['explicit_dt_safety'] is 0.8 (as given; 0.9 by default)."],
     ["(Rayleigh alpha) is 0", "Results are kept every"]),
])
def test_a_given_setting_that_is_used_has_one_row_and_it_is_the_owner_s(kind, given, rows, gone):
    result = run(make(kind, **{"solver": inhouse(), **given}), confidence=False)
    for text in rows:
        (row,) = [a for a in result.assumptions if a.text.startswith(text)]
        assert row.source == "owner", text
    everything = said(result.assumptions)
    for text in gone:
        assert text not in everything, text
    assert unused(result) == {}


def test_a_setting_at_its_default_is_never_the_owner_s():
    for kind in ("static", "nonlinear_static"):
        rows = run(make(kind, solver=inhouse(device="auto", precision="mixed")), confidence=False).assumptions
        assert not [a.text for a in rows if a.source == "owner"]


def test_every_given_text_is_well_formed():
    from fea.studies.assumptions import DEFAULT_ASSUMPTIONS, GIVEN_ONLY

    for d in (*DEFAULT_ASSUMPTIONS, *GIVEN_ONLY):
        assert not d.given or ("{how}" in d.given and "default" not in d.given), d.key
    assert all(d.given and not d.text for d in GIVEN_ONLY)
    assert not {d.path for d in GIVEN_ONLY if d.key != "event_first_increment"} & {d.path for d in DEFAULT_ASSUMPTIONS}


def test_an_option_named_inside_a_longer_one_still_has_its_row():
    study = make("static", solver=inhouse(extra={"error_estimate": False}))
    said_already = [type(study_row)(text="solver.extra['error_estimate_more'] is 1", source="owner") for study_row in collect_assumptions(study)[:1]]
    assert len(given_options(study, "linear", said_already)) == 1


PRESSED = [PressureLoad(faces=F(2), magnitude=1e4)]


@pytest.mark.parametrize("kind, extra, more, why", [
    ("nonlinear_static", {"nl_pressure": "dead"}, {}, "the study has no pressure load"),
    ("nonlinear_static", {"nl_load_stiffness": "none"}, {}, "the study has no pressure load"),
    ("nonlinear_static", {"nl_pressure": "dead", "nl_load_stiffness": "none"}, {"loads": PRESSED}, "the pressure does not follow the deformed faces"),
    ("dynamic", {"explicit_pressure": "dead"}, {"transient": TransientOptions(duration=2.0e-6, scheme="explicit")}, "the study has no pressure load"),
    ("modal", {"error_estimate": False}, {"loads": []}, "the stress error is estimated in a static and a thermal stress study only"),
])
def test_an_option_without_effect_is_said_not_to_be_used(kind, extra, more, why):
    """Given under its older name, or in a study whose results it does not change."""
    result = run(make(kind, solver=inhouse(extra=extra), **more), confidence=False)
    key = list(extra)[-1]
    assert unused(result) == {f"solver.extra['{key}'] = {extra[key]!r}": why}
    assert len([a for a in result.assumptions if key in a.text and f"not used: {why}" in a.text]) == 1


SMALL = {"plasticity": False, "large_deformation": False}


@pytest.mark.parametrize("kind, key, more", [
    ("nonlinear_static", "nl_pressure", {}), ("dynamic", "explicit_pressure", {"transient": TransientOptions(duration=2.0e-6, scheme="explicit")})])
def test_a_dead_pressure_asked_for_with_small_deformation_is_stated_too(kind, key, more):
    """It keeps its direction then anyway; there was no row on the pressure at all. The new name of the setting says the same."""
    result = run(make(kind, solver=inhouse(extra={key: "dead"}), loads=PRESSED, nonlinear=SMALL, **more), confidence=False)
    rows = [a for a in result.assumptions if "ressure" in a.text and "direction" in a.text]
    assert [(a.source, a.text) for a in rows] == [("owner", f"The direction of a pressure is 'dead' (as given by solver.extra['{key}']).")] and unused(result) == {}
    by_name = collect_assumptions(make(kind, solver=inhouse(), loads=PRESSED, nonlinear={**SMALL, "pressure": "dead"}, **more))
    assert [a.source for a in by_name if a.text == "The direction of a pressure is 'dead' (as given)."] == ["owner"]


def test_the_settings_of_a_line_search_that_is_switched_off_are_not_used():
    extra = {"nl_line_search": False, "nl_line_search_steps": 3}
    result = run(make("nonlinear_static", solver=inhouse(extra=extra)), confidence=False)
    assert unused(result) == {"solver.extra['nl_line_search_steps'] = 3": "solver.extra['nl_line_search'] = False switches the line search off"}
    assert len([a for a in result.assumptions if "nl_line_search_steps" in a.text]) == 1
    on = run(make("nonlinear_static", solver=inhouse(extra={"nl_line_search_steps": 3})), confidence=False)
    assert unused(on) == {} and len([a for a in on.assumptions if "nl_line_search_steps" in a.text and a.source == "owner"]) == 1


#: Rows that give the value of the key in other words and do not name it.
IN_OTHER_WORDS = {"ccx_residual_tolerance": "An increment is accepted when", "ccx_correction_tolerance": "An increment is accepted when"}


def away_from(default, key):
    named = {"nl_pressure": "dead", "ccx_contact_type": "mortar", "ccx_contact_bonded_method": "tied_contact", "ccx_contact_dependent": "a", "ccx_hht_alpha": -0.1,
             "nl_model": "svk", "nl_load_stiffness": "none", "nl_arc_branch": "switch", "nl_element_device": "cpu", "nl_load_points": [0.5], "nl_rule_points": 15}
    if key in named:
        return named[key]
    return not default if isinstance(default, bool) else 0.5 * default if isinstance(default, float) else 18


@pytest.mark.parametrize("backend", ["inhouse", "ccx"])
@pytest.mark.parametrize("curved", [False, True], ids=["linear model", "nonlinear model"])
def test_every_key_of_every_table_has_one_row_in_a_nonlinear_study(backend, curved):
    """One key at a time, away from its default. ccx_max_iterations had two in a linear model: the owner's, and that it was not used."""
    from fea.studies.extras import option_tables

    plain = make("nonlinear_static", solver=inhouse(backend=backend), loads=PRESSED, nonlinear={"plasticity": False, "large_deformation": curved})
    record, wrong = run(plain, confidence=False).provenance, {}
    assert backend != "ccx" or record.linear_model is not curved
    for table in option_tables().values():
        for key, (default, _) in table.items():
            if key == "nl_pressure" and curved and backend == "inhouse":
                continue  # the run itself writes that row: test_follower_thermal.py
            study = plain.model_copy(update={"solver": plain.solver.model_copy(update={"extra": {key: away_from(default, key)}})})
            made = record.model_copy(update={"options": {**(record.model_extra.get("options") or {}), "pressure": "dead"}}) if key == "nl_pressure" else record
            rows = [a.text for a in collect_assumptions(study, provenance=made) if re.search(rf"\b{key}\b", a.text) and (a.source == "owner" or "not used" in a.text)]
            if not rows and key in IN_OTHER_WORDS:
                rows = [a.text for a in collect_assumptions(study, provenance=made) if a.source == "owner" and a.text.startswith(IN_OTHER_WORDS[key])]
            if len(rows) != 1:
                wrong[key] = rows
    assert wrong == {}


# ------------------------------------------------------------------------------------------ the file's unit
def test_a_file_without_a_unit_is_said_to_give_none():
    plain = model()
    checks = [GateCheck(code="unit_not_declared", severity="warn", passed=False, message="no unit")]
    (row,) = [a for a in collect_assumptions(make("static"), geometry=plain.model_copy(update={"gate": GateReport(passed=True, checks=checks)}))
              if a.topic == "geometry" and "per unit" in a.text]
    assert row.source == "default" and row.text == "The file of 'plate' gives no unit; mm was assumed (0.001 m per unit)."
    declared = said(collect_assumptions(make("static"), geometry=plain), "geometry")
    assert "Lengths in 'plate' were read as mm (0.001 m per unit), as the file states." in declared and "assumed" not in declared


# ------------------------------------------------------------------------------------------ where the element size came from
def size_row(source: str, **recipe) -> tuple[str, str]:
    mesh, _ = meshed(MeshRecipe(**recipe))
    mesh.meta["resolved"]["size_source"] = source
    (row,) = [a for a in collect_assumptions(make("static"), mesh=mesh) if a.text.startswith("The element size is ")]
    return row.text.partition("(")[2], row.source


@pytest.mark.parametrize("source, recipe, words, not_words", [
    ("estimated_thickness_limited", {}, "limit", "chosen by the mesher"),
    ("estimated_thickness_limited", {"elements_through_thickness": 6}, "the 6 elements asked for through the estimated wall", "fidelity level"),
    ("estimated_thickness", {"elements_through_thickness": 6}, "from an estimated wall thickness and the 6 elements asked for through it", "fidelity level"),
    ("estimated_thickness", {"extra": {"elements_through_thickness": 6}}, "the 6 elements asked for through it", "fidelity level"),
    ("estimated_thickness", {}, "fidelity level", "asked for through"),
    ("estimated_thickness_capped", {"elements_through_thickness": 6}, "the 6 elements asked for", "chosen by the mesher"),
    ("wall_thickness", {"size": "5 mm", "elements_through_thickness": 4}, "finer than the 5 mm given", "as given"),
])
def test_the_reason_for_the_element_size_is_the_one_that_decided(source, recipe, words, not_words):
    text, by = size_row(source, **recipe)
    assert words in text and not_words not in text, text
    assert by == "default"


def test_a_size_that_was_kept_is_as_given():
    assert size_row("given", size="5 mm") == ("as given).", "owner")


def test_every_size_source_of_the_mesher_has_words():
    import inspect
    import re

    from fea.mesh import recipes
    from fea.studies.assumptions import _SIZE_FROM

    named = set(re.findall(r'"((?:estimated_)?(?:wall_)?thickness\w*|bounding_box)"', inspect.getsource(recipes))) & {
        "bounding_box", "wall_thickness", "estimated_thickness", "estimated_thickness_capped", "estimated_thickness_limited"}
    assert "estimated_thickness_limited" in named and named <= set(_SIZE_FROM)


# ------------------------------------------------------------------------------------------ the reason for the CPU
def test_a_cpu_solver_named_with_the_gpu_has_the_reason_in_the_sentence():
    record = Provenance(backend="inhouse-cpu", linear_solver="mumps", precision="fp64", device="cpu", solve_device="cpu")
    study = make("nonlinear_static", solver=SolverOptions(backend="inhouse", device="gpu", linear_solver="mumps"))
    text = said(collect_assumptions(study, provenance=record), "solver")
    assert ("solver.device = 'gpu' was given and the equations were solved on the CPU all the same: MUMPS (direct), which solver.linear_solver names, "
            "runs on the CPU only.") in text and "notes of the run" not in text
    assert "MUMPS (direct), which solver.linear_solver names, runs on the CPU only" in settings_not_used(study, record)["solver.device = 'gpu'"]


def test_the_notes_are_pointed_to_only_when_they_say_why():
    study = make("static", solver=SolverOptions(backend="inhouse", device="gpu"))
    fields = {"backend": "inhouse-cpu", "linear_solver": "superlu", "precision": "fp64", "device": "cpu", "solve_device": "cpu"}
    silent = said(collect_assumptions(study, provenance=Provenance(**fields)), "solver")
    assert "solved on the CPU all the same." in silent and "notes of the run" not in silent
    told = said(collect_assumptions(study, provenance=Provenance(**fields, notes=["no GPU was found"])), "solver")
    assert "solved on the CPU all the same; the notes of the run say why." in told
    small = said(run(make("static", solver=inhouse(device="gpu")), confidence=False).assumptions, "solver")
    assert "unknowns is solved there (solver.extra['small_system_dofs'] = 0 sends it to the GPU)" in small


def test_in_a_cpu_lane_the_lane_is_the_reason_for_no_gpu(monkeypatch):
    """The engine gives the worker of a CPU lane no GPU: nobody switched it off."""
    from fea.studies.inhouse import find_gpu_card

    monkeypatch.setattr("fea.core.gpu.gpu_allowed", lambda: False)
    monkeypatch.setenv("FEA_GPU_DEVICE", "none")
    assert find_gpu_card() == (None, "GPU use is switched off for this process (FEA_GPU_DEVICE is none)")
    monkeypatch.setattr(sys.modules["__main__"], "__spec__", SimpleNamespace(name="fea.engine.worker"), raising=False)
    assert find_gpu_card() == (None, "this job runs on a CPU lane, which is given no GPU")


# ------------------------------------------------------------------------------------------ hints of a refusal
def test_a_wrong_contact_setting_of_an_explicit_event_is_not_sent_to_calculix():
    event = {"loads": [ForceLoad(faces=F(2), vector=(0, 0, -10))], "transient": TransientOptions(duration=2.0e-6, scheme="explicit")}
    for key, value in (("explicit_contact_penalty", -1.0), ("explicit_contact_penalty", "stiff")):
        cell = supported(make("dynamic", solver=inhouse(extra={key: value}), **event), bar(), {1: ALU})["dynamic"]["inhouse"]
        assert cell.code == "explicit_study_not_supported" and key in cell.reason
        assert "ccx" not in cell.hint and cell.hint.startswith("remove or change that input"), cell.hint


def test_a_refused_cooling_study_says_what_to_change():
    from fea.cooling.study import refusal_hint

    study = make("electronics_cooling", loads=[], supports=[], thermal=[HeatFlow(faces=F(2), power=1.0)])
    cell = supported(study)["electronics_cooling"]["inhouse"]
    assert cell.status == "no" and cell.hint == refusal_hint(study) and "environment" in cell.hint


# ------------------------------------------------------------------------------------------ a comparison
def test_solver_options_are_compared_one_by_one():
    a = make("static", solver=inhouse(extra={"small_system_dofs": 6000, "error_estimate": True, "gpu_solve_min_dofs": 5}))
    b = make("static", solver=inhouse(extra={"small_system_dofs": 0, "error_estimate": True, "gpu_assembly_min_elements": 9}))
    assert diff_studies(a, b) == ["Solver option 'small_system_dofs' changed from 6000 to 0.", "Solver option 'gpu_solve_min_dofs' removed; it was 5.",
                                  "Solver option 'gpu_assembly_min_elements' added: 9."]
    assert diff_studies(a, a) == []


# ------------------------------------------------------------------------------------------ the heat balance of a part at one temperature
@pytest.mark.parametrize("kind", ["thermal", "thermal_stress"])
@pytest.mark.parametrize("conditions", [[HELD], [HELD, Convection(faces=F(2), coefficient=40.0, ambient_temperature="60 degC")]])
def test_a_part_held_at_one_temperature_has_a_heat_balance_that_passes(kind, conditions):
    more = {"loads": [], "supports": []} if kind == "thermal" else {"loads": []}
    result = run(make(kind, thermal=conditions, solver=inhouse(), **more), box_mesh((0.2, 0.02, 0.02), (12, 3, 3)))
    (row,) = [c for c in result.confidence.checks if c.name == "thermal_balance"]
    assert row.status == "pass" and row.value == 0.0 and row.message.startswith("No heat flows in or out."), row.message


def test_a_real_imbalance_still_fails_beside_the_round_off():
    from fea.studies.gates import thermal_balance_gate

    assert thermal_balance_gate(5.0, 0.0, round_off=1e-9).status == "fail"
    assert thermal_balance_gate(2e-9, 0.0, round_off=1e-9).status == "fail"  # above what rounding can leave
    small = thermal_balance_gate(3e-10, 1e-10, round_off=1e-9)
    assert small.status == "pass" and small.value == 0.0 and "What is left (3e-10 W) is rounding error." in small.message
    assert thermal_balance_gate(float("nan"), 0.0, round_off=1e-9).status == "fail"


def test_heat_that_goes_missing_in_a_real_run_fails_on_the_card():
    """50 mW too little at the held face of a part that carries 1 W: far above rounding, so the floor does not hide it."""
    from fea.studies.evidence import card_for_result

    mesh, study = bar(), make("thermal", loads=[], supports=[], thermal=[HELD, HeatFlow(faces=F(2), power=1.0)], solver=inhouse())
    result = run(study, mesh, confidence=False)
    for share, status in ((0.0, "pass"), (0.05, "fail")):
        fields = result.steps[0].node_fields
        step = replace(result.steps[0], node_fields={**fields, "reaction_heat": fields["reaction_heat"] * (1 - share)})
        changed = ResultSet(study=result.study, steps=[step], provenance=result.provenance)
        card = card_for_result(mesh, study, {1: ALU}, changed, geometry=CLEAN, thickness_device="numpy")
        assert {c.name: c.status for c in card.checks}["thermal_balance"] == status


# ------------------------------------------------------------------------------------------ run-twice determinism
SLIDING = [Frictionless(faces=F(1)), Frictionless(faces=F(3)), Frictionless(faces=F(5))]  # no stress peak at a clamped edge


@pytest.mark.parametrize("kind, options", [("static", {"supports": SLIDING, "loads": [ForceLoad(faces=F(2), vector=(100, 0, 0))]}), ("modal", {"loads": [], "modal": {"n_modes": 2}}),
                                           ("buckling", {"loads": [ForceLoad(faces=F(2), vector=(-100, 0, 0))], "buckling": {"n_modes": 1}})])
def test_a_clean_accurate_modal_or_buckling_study_reaches_the_verdict_of_a_static_one(kind, options):
    mesh = box_mesh((0.2, 0.02, 0.02), (20, 3, 3))
    result = run(make(kind, mesh=MeshRecipe(fidelity="accurate"), solver=inhouse(), **options), mesh, geometry=CLEAN)
    checks = {c.name: c for c in result.confidence.checks}
    assert checks["fidelity"].status != "warn" and "gates are missing" not in result.confidence.model_dump_json()
    text = checks["fidelity"].message
    assert text.count("run-twice determinism") == (kind != "static")
    if kind != "static":  # a second eigen solve is made on a model of this size, and the card grades the difference
        assert checks["eigen_determinism"].status == "pass" and "eigen_determinism" not in checks["fidelity"].details["not_run"]
    assert result.confidence.status == "pass", [(c.name, c.message) for c in checks.values() if c.status in ("warn", "fail")]
