"""A CalculiX result says what it assumed, for every study type, and a setting CalculiX does not use is said or refused."""

from __future__ import annotations

import dataclasses
from pathlib import Path

import pytest
from test_steps_nonlinear_helpers import two_blocks

from fea.ccx import run_ccx_study
from fea.ccx.contact import ContactOptions
from fea.ccx.steps_nonlinear import (
    DEFAULT_DYNAMIC_INCREMENTS,
    NonlinearControls,
    build_steps,
    planned_outputs,
)
from fea.core.errors import InputError, SolverError
from fea.core.geometry import FacesById
from fea.core.materials import get_material
from fea.core.study import (
    Amplitude,
    BodiesById,
    Contact,
    Convection,
    Fixed,
    FixedTemperature,
    ForceLoad,
    HeatFlow,
    MaterialAssignment,
    MeshRecipe,
    NonlinearOptions,
    PressureLoad,
    Radiation,
    SolverOptions,
    StudySpec,
    ThermalOptions,
    TransientOptions,
)
from fea.core.testing import box_mesh
from fea.studies.assumptions import TOPICS

THREADS = 4
BAR = box_mesh((0.2, 0.02, 0.02), (6, 1, 1))  # faces: x0 1, x1 2, y0 3, y1 4, z0 5, z1 6
ALU = get_material("aluminum_6061_t6")
#: What only the project's own solvers do; none of it may stand in a CalculiX result.
IN_HOUSE_ONLY = ("FP32", "cuDSS", "relative residual", "integration is 'standard'", "linear solver is chosen automatically",
                 "solver's own limit", "chosen by the solver")


def faces(*ids: int) -> FacesById:
    return FacesById(ids=list(ids))


def study(kind: str, *, solver: dict | None = None, **changes) -> StudySpec:
    base = {"name": "bar", "type": kind, "materials": [MaterialAssignment(material="aluminum_6061_t6", bodies=BodiesById(ids=[1]))],
            "supports": [Fixed(faces=faces(1))], "loads": [ForceLoad(faces=faces(2), vector=(0.0, 0.0, -10.0))],
            "solver": SolverOptions(**{"backend": "ccx", "threads": THREADS, **(solver or {})})}
    return StudySpec(**{**base, **changes})


HEAT = {"supports": [], "loads": [], "thermal": [
    HeatFlow(faces=faces(2), power="5 W"), Convection(faces=faces(4), coefficient="40 W/(m^2*K)", ambient_temperature="25 degC"),
    Radiation(faces=faces(3), emissivity=0.8, ambient_temperature="35 degC"), FixedTemperature(faces=faces(1), temperature="60 degC")]}
CASES: dict[str, StudySpec] = {
    "static": study("static"),
    "modal": study("modal", loads=[]),
    "buckling": study("buckling", loads=[ForceLoad(faces=faces(2), vector=(-100.0, 0.0, 0.0))]),
    "thermal": study("thermal", **HEAT),
    "thermal transient": study("thermal", **HEAT, thermal_options=ThermalOptions(transient=True),
                               transient=TransientOptions(duration=100.0, initial_increment=10.0)),
    "thermal_stress": study("thermal_stress", **{**HEAT, "supports": [Fixed(faces=faces(1))]}),
    "nonlinear_static": study("nonlinear_static"),
    "quasi_static": study("quasi_static", transient=TransientOptions(duration=1.0)),
    "dynamic": study("dynamic", transient=TransientOptions(duration=1.0e-3, initial_increment=1.0e-4)),
    "dynamic explicit": study("dynamic", transient=TransientOptions(duration=5.0e-6, scheme="explicit")),
}


def run(tmp_path: Path, spec: StudySpec, mesh=BAR, materials=None, **more):
    return run_ccx_study(mesh, spec, materials or {int(b): ALU for b in mesh.body_ids()}, workdir=tmp_path, **more)


def said(result, topic: str | None = None) -> str:
    return "\n".join(a.text for a in result.assumptions if topic in (None, a.topic))


# ------------------------------------------------------------------------------------------- item 1: every type
@pytest.mark.ccx
@pytest.mark.parametrize("name", list(CASES))
def test_every_study_type_states_what_it_assumed(tmp_path, name):
    spec = CASES[name].model_copy(update={"assumptions": ["The bolted end is rigid."]})
    result = run(tmp_path, spec)
    text = said(result)
    assert result.assumptions[0].text == "The bolted end is rigid." and result.assumptions[0].source == "owner"
    assert {a.source for a in result.assumptions} >= {"owner", "engine", "default"} and {a.topic for a in result.assumptions} <= set(TOPICS)
    for words in ("3D solid of 10-node tetrahedra", "generic library values", "discretization error", "CalculiX's own rule: 4 points in each element",
                  "computed on the CPU in FP64"):
        assert text.count(words) == 1, words
    assert not [w for w in IN_HOUSE_ONLY if w in text]
    assert len({a.text for a in result.assumptions}) == len(result.assumptions)  # nothing is said twice
    if name != "dynamic explicit":
        assert f"with its equation solver {result.provenance.linear_solver}" in said(result, "solver")
    else:
        assert "without an equation system" in said(result, "solver") and "Newton" not in text


@pytest.mark.ccx
def test_the_material_notes_of_the_deck_are_assumptions_and_plasticity_is_said_once(tmp_path):
    text = said(run(tmp_path / "a", CASES["nonlinear_static"]), "material")
    assert "perfectly plastic at the yield strength 276 MPa" in text and "stays linear elastic" not in text and "Plasticity is on" in text
    rigid = ALU.model_copy(update={"yield_strength": None, "ultimate_strength": None, "plastic_curve": None})
    text = said(run(tmp_path / "b", CASES["nonlinear_static"], materials={1: rigid}), "material")
    assert "no material has a yield strength or a plastic curve" in text and "Plasticity is" not in text


@pytest.mark.ccx
def test_events_and_transients_state_their_increments_and_output_times(tmp_path):
    text = said(run(tmp_path / "a", CASES["dynamic"]), "solver")
    assert "Time increments start at 100 µs (as given), never grow beyond that" in text
    assert "Results are written at 20 evenly spaced times (the default; no output interval given), every 50 µs" in text
    assert "below 0.5 % of the average force (2 % from iteration 9 on)" in text and "below 1 % of the change" in text
    assert "alpha -0.05, the default" in said(run(tmp_path / "b", CASES["dynamic"]), "physics")
    text = said(run(tmp_path / "c", CASES["thermal transient"]), "solver")
    assert "10 equal steps of 10 s (from transient.initial_increment), backward Euler. The result keeps every step" in text


@pytest.mark.ccx
def test_buckling_says_that_the_reversed_load_was_not_looked_at(tmp_path):
    text = said(run(tmp_path, CASES["buckling"]), "solver")
    assert "positive buckling factors only: whether the part buckles with every load reversed was not looked at" in text
    assert "buckling_negative_modes" in text  # and which solver can


@pytest.mark.ccx
def test_each_contact_is_stated_as_it_was_written(tmp_path):
    mesh = two_blocks()
    spec = study("nonlinear_static", materials=[MaterialAssignment(material="aluminum_6061_t6", bodies=BodiesById(ids=[1, 2]))],
                 supports=[Fixed(faces=faces(5))], loads=[PressureLoad(faces=faces(12), magnitude=1.0e5)],
                 contacts=[Contact(kind="bonded", faces_a=faces(6), faces_b=faces(11))])
    tie = run(tmp_path / "tie", spec, mesh)
    assert "contacts[0] is written as a constraint (*TIE)" in said(tie, "contact")
    assert tie.provenance.contact_methods[0]["method"] == "tie"
    stiff = run(tmp_path / "stiff", spec.model_copy(update={"solver": SolverOptions(threads=THREADS, extra={"ccx_contact_bonded_method": "tied_contact"})}), mesh)
    k = stiff.provenance.contact_methods[0]["normal_stiffness"]
    assert f"contacts[0] is a stiff contact that never opens with a stiffness of {k:.3g} Pa/m" in said(stiff, "contact")


# ------------------------------------------------------------------------------------------- item 2: heat
@pytest.mark.ccx
def test_a_heat_result_states_each_condition_with_its_values(tmp_path):
    rows = [a for a in run(tmp_path, CASES["thermal"]).assumptions if a.source == "owner"]
    text = "\n".join(a.text for a in rows)
    assert len(rows) == 4 and {a.topic for a in rows} == {"load"}
    for words in ("Heat flow: 5 W into face 2 (400 mm²)", "Convection: 40 W/(m²·K) to 25 °C ambient on face 4",
                  "Radiation: emissivity 0.8 with a view factor of 1 to 35 °C surroundings on face 3", "Fixed temperature: 60 °C on face 1"):
        assert words in text, words


# ------------------------------------------------------------------------------- items 3 and 6: settings not used
GIVEN = {"device": "gpu", "precision": "emulated", "integration": "full", "tolerance": 1.0e-8, "linear_solver": "cudss",
         "extra": {"nl_line_search": False, "ccx_direct": True, "buckling_negative_modes": 1, "error_estimate": False}}


@pytest.mark.ccx
def test_settings_calculix_does_not_read_are_said_in_the_result(tmp_path):
    result = run(tmp_path, study("static", solver=GIVEN))
    solver, notes = said(result, "solver"), "\n".join(result.provenance.notes)
    names = ("solver.device = 'gpu'", "solver.precision = 'emulated'", "solver.integration = 'full'", "solver.tolerance = 1e-08",
             "solver.linear_solver = 'cudss'", "solver.extra['nl_line_search']", "solver.extra['ccx_direct']", "solver.extra['buckling_negative_modes']")
    for name in names:
        assert name in solver and name in notes, name
    assert solver.count("error_estimate") == 1 and "solver.extra['error_estimate'] is False (as given; True by default)" in solver  # read after the solve, whoever solved
    row = next(c for c in result.checks if c.name == "settings_not_used")
    assert row.status == "warn" and set(row.details["settings"]) == set(result.provenance.settings_not_used) and len(row.details["settings"]) == len(names)
    assert result.provenance.integration == "calculix"  # what ran, not what was asked


@pytest.mark.ccx
def test_a_run_that_used_everything_has_no_such_warning(tmp_path):
    result = run(tmp_path, study("static", solver={"precision": "double", "integration": "calculix"}))
    assert result.provenance.settings_not_used == {} and not [c for c in result.checks if c.name == "settings_not_used"]


@pytest.mark.ccx
def test_increments_of_a_model_with_nothing_nonlinear_are_said_to_have_no_effect(tmp_path):
    spec = study("nonlinear_static", nonlinear=NonlinearOptions(large_deformation=False, plasticity=False, initial_increment=0.05))
    result = run(tmp_path, spec)
    text = said(result, "solver")
    assert "CalculiX solves it in one linear increment, without iterations" in text and "nonlinear.initial_increment = 0.05 was given and is not used" in text
    assert "first increment is" not in text and "Newton" not in text and result.provenance.linear_model is True


@pytest.mark.parametrize("kind, extra, more, unused", [
    ("nonlinear_static", {"ccx_output_frames": 5}, {}, True),
    ("nonlinear_static", {"ccx_direct": True}, {}, False),
    ("nonlinear_static", {"ccx_direct": False}, {}, False),  # its default: nothing was asked for
    ("quasi_static", {"ccx_output_frames": 5}, {}, False),
    ("quasi_static", {"ccx_output_frames": 5}, {"output_interval": 0.1}, True),
    ("dynamic", {"ccx_hht_alpha": -0.1}, {}, False),
    ("dynamic", {"ccx_hht_alpha": -0.1}, {"scheme": "explicit"}, True),
    ("dynamic", {"ccx_max_cutbacks": 9}, {"scheme": "explicit"}, True),
    ("dynamic", {"ccx_explicit_output_every": 7}, {}, True),
    ("dynamic", {"ccx_dynamic_max_increment": 0.5, "ccx_direct": True}, {}, True),
    ("dynamic", {"ccx_dynamic_max_increment": 0.005}, {}, False),
    ("nonlinear_static", {"ccx_line_search_min": 0.1}, {}, True),  # no contact
    ("nonlinear_static", {"ccx_contact_stiffness_factor": 10.0}, {}, True),
])
def test_an_option_that_does_not_act_in_a_study_is_named(kind, extra, more, unused):
    from fea.ccx.extras import unused_settings

    transient = {} if kind == "nonlinear_static" else {"transient": TransientOptions(duration=1.0, **more)}
    found = unused_settings(study(kind, solver={"extra": extra}, **transient))
    assert [k for k in found if next(iter(extra)) in k] == ([f"solver.extra['{next(iter(extra))}'] = {next(iter(extra.values()))!r}"] if unused else [])


@pytest.mark.parametrize("kind, scheme, given, unused", [
    ("dynamic", "implicit", 3, True), ("dynamic", "implicit", 5000, False), ("dynamic", "explicit", 3, True),
    ("quasi_static", "implicit", 3, True), ("quasi_static", "implicit", 100, False), ("nonlinear_static", None, 3, False)])
def test_a_limit_on_the_increments_that_an_event_does_not_keep_is_named(kind, scheme, given, unused):
    from fea.ccx.extras import unused_settings

    time = {"transient": TransientOptions(duration=1.0e-4, scheme=scheme)} if scheme else {}
    spec = study(kind, nonlinear=NonlinearOptions(max_increments=given), **time)
    assert (f"nonlinear.max_increments = {given}" in unused_settings(spec, event_limits=True)) is unused
    written = int(build_steps(spec, BAR, {1: ALU}).step_text.split("INC=")[1].split("\n")[0])
    assert (written > given) is unused or written == given


def test_a_study_calculix_refuses_does_not_stop_the_list_of_unused_settings():
    from fea.ccx.extras import unused_settings

    refused = event(0.001, 0.01, ccx_direct=True).model_copy(update={"nonlinear": NonlinearOptions(max_increments=3)})
    with pytest.raises(InputError):
        build_steps(refused, BAR, {1: ALU})
    assert unused_settings(refused, event_limits=True) == {}


def test_the_options_table_holds_the_values_the_writers_use():
    from fea.ccx.extras import EXTRA_OPTIONS

    fields = {f"ccx_{f.name}": f.default for f in dataclasses.fields(NonlinearControls)}
    fields |= {f"ccx_contact_{f.name}": f.default for f in dataclasses.fields(ContactOptions)}
    other = {"ccx_frd_binary", "ccx_node_print", "ccx_ip_stress", "ccx_buckle_accuracy", "ccx_frequency_storage", "ccx_time_limit"}
    assert set(EXTRA_OPTIONS) == set(fields) | other
    assert {k: EXTRA_OPTIONS[k][0] for k in fields} == fields and all(text.strip() for _, text in EXTRA_OPTIONS.values())


@pytest.mark.ccx
def test_a_misspelt_calculix_option_is_refused(tmp_path):
    with pytest.raises(InputError) as caught:
        run(tmp_path, study("dynamic", transient=TransientOptions(duration=1.0e-3), solver={"extra": {"ccx_dynamic_max_incremnt": 1.0e-5}}))
    assert caught.value.code == "bad_option" and "ccx_dynamic_max_incremnt" in caught.value.message and "ccx_dynamic_max_increment" in caught.value.hint
    assert not list(tmp_path.glob("*.inp"))


def increments_line(spec: StudySpec) -> list[float]:
    lines = build_steps(spec, BAR, {1: ALU}).step_text.splitlines()
    return [float(x) for x in lines[next(i for i, line in enumerate(lines) if line.startswith("*DYNAMIC")) + 1].split(",")]


def event(limit: float | None, first: float | None = None, **extra) -> StudySpec:
    extra = extra if limit is None else {"ccx_dynamic_max_increment": limit, **extra}
    return study("dynamic", transient=TransientOptions(duration=1.0, initial_increment=first), solver={"extra": extra})


def test_a_largest_increment_below_the_default_first_one_acts():
    default = 1.0 / DEFAULT_DYNAMIC_INCREMENTS
    assert increments_line(event(None))[::3] == [default, default]
    assert increments_line(event(default / 4))[::3] == [default / 4, default / 4]  # first and largest
    assert increments_line(event(default * 4))[::3] == [default, default * 4]
    assert increments_line(event(0.02, 0.01))[::3] == [0.01, 0.02]
    # the step is allowed the increments that takes, and fixed increments follow the limit too
    text = build_steps(event(default / 4), BAR, {1: ALU}).step_text
    assert int(text.split("INC=")[1].split("\n")[0]) >= 4 * DEFAULT_DYNAMIC_INCREMENTS
    assert increments_line(event(default / 4, ccx_direct=True)) == [default / 4, 1.0]
    assert planned_outputs(event(default / 4, ccx_direct=True), BAR, {1: ALU}) == 20


def test_a_largest_increment_below_the_first_one_given_is_refused():
    with pytest.raises(InputError) as caught:
        increments_line(event(0.001, 0.01))
    assert caught.value.code == "bad_increments"
    assert "transient.initial_increment" in caught.value.message and "ccx_dynamic_max_increment" in caught.value.message


@pytest.mark.ccx
def test_a_result_says_that_a_low_limit_on_the_increments_did_not_act(tmp_path):
    result = run(tmp_path, CASES["quasi_static"].model_copy(update={"nonlinear": NonlinearOptions(max_increments=3)}))
    assert "nonlinear.max_increments = 3 was given and is not used: this event may always take 40 increments" in said(result, "solver")
    assert next(c for c in result.checks if c.name == "settings_not_used").status == "warn"


@pytest.mark.ccx
def test_the_result_states_the_largest_increment_that_acted(tmp_path):
    spec = study("dynamic", transient=TransientOptions(duration=1.0e-3), solver={"extra": {"ccx_dynamic_max_increment": 5.0e-6}})
    result = run(tmp_path, spec)
    assert "Time increments start at 5 µs (ccx_dynamic_max_increment), never grow beyond that" in said(result, "solver")
    assert result.provenance.ccx_increments >= 200


# --------------------------------------------------------------------- the caveats of CalculiX's explicit scheme
def test_an_explicit_study_states_the_caveats_of_the_explicit_scheme():
    """``explicit_notes`` had no caller, so none of what is known of ``*DYNAMIC, EXPLICIT`` reached a result."""
    from fea.ccx.assumptions import statements
    from fea.ccx.steps_nonlinear import EXPLICIT_NOTES, explicit_notes

    assert explicit_notes() == tuple(EXPLICIT_NOTES.values()) and len(EXPLICIT_NOTES) == 7  # the whole list, as before
    spec = CASES["dynamic explicit"]
    assert explicit_notes(spec) == (EXPLICIT_NOTES["elements"],)
    rows = {a.text: a for a in statements(spec)[1]}  # before a run: from the study alone
    assert rows[EXPLICIT_NOTES["elements"]].topic == "mesh" and rows[EXPLICIT_NOTES["elements"]].source == "engine"
    assert EXPLICIT_NOTES["contact"] not in rows and not [text for text in rows if "was estimated" in text]
    touching = spec.model_copy(update={"contacts": [Contact(kind="frictionless", faces_a=faces(6), faces_b=faces(11))]})
    assert explicit_notes(touching) == (EXPLICIT_NOTES["elements"], EXPLICIT_NOTES["contact"])
    rows = {a.text: a for a in statements(touching)[1]}
    assert rows[EXPLICIT_NOTES["contact"]].topic == "contact" and rows[EXPLICIT_NOTES["elements"]].topic == "mesh"
    for other in ("dynamic", "quasi_static", "nonlinear_static", "static"):  # the implicit scheme and the other types: none of it
        assert not {a.text for a in statements(CASES[other])[1]} & set(EXPLICIT_NOTES.values()), other
    # every row is of a known topic, says nothing twice and none of it speaks of iterations
    said_ = [a.text for a in statements(touching)[1]]
    assert len(set(said_)) == len(said_) and {a.topic for a in statements(touching)[1]} <= set(TOPICS) and "Newton" not in "\n".join(said_)


def test_a_smallest_increment_above_the_estimate_is_the_size_the_run_was_planned_with():
    """The writer sizes the increment limit and the output frequency with it, so the record and the row name it."""
    from fea.ccx.assumptions import statements
    from fea.ccx.steps_nonlinear import describe
    from fea.core.results import Provenance

    plain = CASES["dynamic explicit"]
    estimate = describe(plain, BAR, {1: ALU})["explicit_increment_estimate"]
    for factor, replaced in ((3.0, True), (0.5, False)):
        spec = plain.model_copy(update={"solver": plain.solver.model_copy(update={"extra": {"ccx_explicit_min_increment": factor * estimate}})})
        facts = describe(spec, BAR, {1: ALU})
        assert facts["explicit_increment_estimate"] == estimate
        assert facts["explicit_increment_planned"] == pytest.approx(max(factor, 1.0) * estimate)
        (row,) = [a.text for a in statements(spec, Provenance(backend="ccx-multisolver", **facts))[1] if "was estimated" in a.text]
        assert ("so the run was sized with" in row) is replaced


@pytest.mark.ccx
def test_an_explicit_result_states_the_caveats_and_the_time_step_it_was_sized_with(tmp_path):
    from fea.ccx.steps_nonlinear import EXPLICIT_NOTES, EXPLICIT_STEP_FACTOR, describe, element_transit_time

    result = run(tmp_path / "explicit", CASES["dynamic explicit"])
    facts = result.provenance.model_extra
    transit = element_transit_time(BAR, {1: ALU})
    assert facts["element_transit_time"] == pytest.approx(transit, rel=1e-12)
    assert facts["explicit_increment_estimate"] == pytest.approx(EXPLICIT_STEP_FACTOR * transit, rel=1e-12)
    assert facts["explicit_increment_estimate"] == describe(CASES["dynamic explicit"], BAR, {1: ALU})["explicit_increment_estimate"]
    assert EXPLICIT_NOTES["elements"] in said(result, "mesh") and EXPLICIT_NOTES["contact"] not in said(result)
    row = next(a.text for a in result.assumptions if "was estimated" in a.text)
    assert row.startswith("Before the run the time step was estimated at ") and f"{EXPLICIT_STEP_FACTOR:g} of the " in row
    assert "CalculiX computes the step it really takes" in row
    # the step CalculiX took is of the size of the estimate (the factor was measured on this element type)
    took = float(CASES["dynamic explicit"].transient.duration) / result.provenance.ccx_increments
    print(f"[measured] estimate {facts['explicit_increment_estimate']:.3e} s, CalculiX took {took:.3e} s on average")
    assert 0.5 < took / facts["explicit_increment_estimate"] < 2.0
    implicit = run(tmp_path / "implicit", CASES["dynamic"])
    assert "explicit_increment_estimate" not in implicit.provenance.model_extra and "was estimated" not in said(implicit)
    assert EXPLICIT_NOTES["elements"] not in said(implicit)


# --------------------------------------------------------------------------------- item 7: strong radiation
SLAB = box_mesh((0.05, 0.05, 0.01), (4, 4, 2))


def hot_slab(kind: str = "thermal", **changes) -> StudySpec:
    return study(kind, **{"supports": [], "loads": [], "thermal": [
        HeatFlow(faces=faces(6), power=20.0), Radiation(faces=faces(5), emissivity=0.9, view_factor=0.1, ambient_temperature="20 degC")], **changes})


@pytest.mark.ccx
def test_strong_radiation_that_does_not_settle_says_what_to_do_first(tmp_path):
    with pytest.raises(SolverError) as caught:
        run(tmp_path, hot_slab(), SLAB)
    hint = caught.value.hint
    assert caught.value.code == "ccx_failed" and "radiation" in caught.value.message and "*ERROR" not in caught.value.message
    advice, _, log = hint.partition("Last lines of the CalculiX log")
    assert advice.index("'inhouse'") < advice.index("thermal_options.initial_temperature (now 20 degC") < advice.index(str(tmp_path))
    assert "cutbacks" in log and "cutbacks" not in advice
    # the temperature it names is a start from which CalculiX does get there, and the in-house solver agrees
    level = float(advice.split("at about ")[1].split(" degC")[0])
    result = run(tmp_path / "again", hot_slab(thermal_options=ThermalOptions(initial_temperature=f"{level} degC")), SLAB)
    found = float(result.steps[-1].node_fields["temperature"].min()) - 273.15
    assert found == pytest.approx(level, abs=1.0)


@pytest.mark.ccx
def test_the_folder_is_not_said_to_be_kept_when_it_is_temporary(tmp_path):
    with pytest.raises(SolverError) as caught:
        run(tmp_path, hot_slab(), SLAB, keep_files=False)
    assert "was kept" not in caught.value.hint and "Last lines of the CalculiX log" in caught.value.hint


# ---------------------------------------------------------------------------------- inputs that have no effect
@pytest.mark.ccx
def test_inputs_the_type_does_not_use_are_stated(tmp_path):
    spec = study("static", thermal=HEAT["thermal"][:1], loads=[ForceLoad(faces=faces(2), vector=(0.0, 0.0, -10.0), amplitude="up")],
                 amplitudes=[Amplitude(name="up", points=[(0.0, 0.0), (1.0, 1.0)])], mesh=MeshRecipe(size="1 mm"))
    text = said(run(tmp_path, spec), "load")
    assert "The 1 thermal condition(s) of the study have no effect" in text and "Amplitude(s) up have no effect" in text


# ---------------------------------------------------------------------------------- settings that were given and used
EVENT = {"duration": 1.0, "initial_increment": 0.1, "output_interval": 0.25}


@pytest.mark.ccx
@pytest.mark.parametrize("kind, changes, rows, gone", [
    ("nonlinear_static", {"nonlinear": NonlinearOptions(initial_increment=0.5, max_iterations=12, residual_tolerance=1e-3), "solver": {"extra": {"ccx_max_cutbacks": 9}}},
     ["The first increment is 0.5 of the step (as given).", "At most 12 iterations are allowed in one increment (as given).",
      "An increment is accepted when the largest force left over is below 0.1 %", "solver.extra['ccx_max_cutbacks'] is 9 (as given). "],
     ["first increment is 0.1", "defaults of CalculiX"]),
    ("quasi_static", {"transient": TransientOptions(**EVENT)}, ["The first time increment is 100 ms (as given).", "Results are written every 250 ms (as given)."],
     ["the default; no output interval given"]),
    ("dynamic", {"transient": TransientOptions(duration=1.0e-3, initial_increment=1.0e-4, output_interval=5.0e-4), "solver": {"extra": {"ccx_hht_alpha": -0.1}}},
     ["Time increments start at 100 µs (as given)", "Results are written every 500 µs (as given).",
      "Implicit time integration adds slight numerical damping, mostly at high frequencies (alpha -0.1, as given by ccx_hht_alpha)."], ["(alpha -0.05"]),
    ("modal", {"loads": [], "modal": {"n_modes": 3, "min_frequency": 10.0}},
     ["The first 3 modes are computed (as given); higher modes are not reported.", "Modes below 10 Hz are left out (as given)."], ["No frequency range"]),
])
def test_a_given_setting_that_calculix_uses_has_one_owner_row(tmp_path, kind, changes, rows, gone):
    result = run(tmp_path, study(kind, **changes))
    for text in rows:
        (row,) = [a for a in result.assumptions if a.text.startswith(text)]
        assert row.source == "owner", text
    assert not [text for text in gone if text in "\n".join(a.text for a in result.assumptions)]
    assert result.provenance.settings_not_used == {}


def test_a_first_increment_that_an_explicit_calculix_run_ignores_is_named():
    from fea.ccx.extras import unused_settings

    for scheme, named in (("explicit", True), ("implicit", False)):
        spec = study("dynamic", transient=TransientOptions(duration=1.0e-5, initial_increment=1.0e-9, scheme=scheme))
        assert (unused_settings(spec).get("transient.initial_increment = 1e-09 s") == "CalculiX picks the increments of an explicit run itself") == named


@pytest.mark.ccx
@pytest.mark.parametrize("kind", ["thermal", "thermal_stress"])
def test_a_part_held_at_one_temperature_has_no_failed_heat_balance(kind):
    """The card measures the balance again for a CalculiX result: rounding is not graded against itself there either."""
    from fea.studies.run import run_study

    more = {"supports": []} if kind == "thermal" else {}
    spec = study(kind, loads=[], thermal=[FixedTemperature(faces=faces(1), temperature="60 degC")], **more)
    result = run_study(box_mesh((0.2, 0.02, 0.02), (12, 3, 3)), spec, {1: ALU})
    (row,) = [c for c in result.confidence.checks if c.name == "thermal_balance"]
    assert row.status in ("pass", "info"), row.message
