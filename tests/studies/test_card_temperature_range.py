"""A transient heat run whose temperatures leave the range that its start and boundary values allow.

Heat flows from warm to cold only: a part that starts at 20 degC and is only heated cannot be colder than 20 degC at
any time. Backward Euler with quadratic elements does report such temperatures when the time step is shorter than about
``h^2 rho c / (6 k)`` for the depth h of the elements behind the heated face. The card then warns, names that cause
with the numbers of the run and both ways out (a longer first time step, smaller elements at the face); a run whose
step is long enough gets no warning, and the capacity matrix is as it was.
"""

import dataclasses

import numpy as np
import pytest

from fea.core.geometry import BodiesById, FacesById
from fea.core.materials import Material, get_material
from fea.core.study import (
    Amplitude,
    Convection,
    FixedTemperature,
    HeatFlow,
    InternalHeat,
    MaterialAssignment,
    Radiation,
    SolverOptions,
    StudySpec,
    ThermalOptions,
    TransientOptions,
)
from fea.core.testing import BOX_FACES, box_mesh
from fea.studies.confidence import card_text
from fea.studies.evidence import card_for_result, temperature_range_evidence
from fea.studies.gates import DEFAULTS, TEMPERATURE_RANGE, GateDefaults, check_title, temperature_range_gate
from fea.studies.run import run_study

STEEL = get_material("steel")
MATERIALS = {1: STEEL}
SIZE = (0.15, 0.012, 0.012)
DIVISIONS = (30, 2, 2)
DEPTH = SIZE[0] / DIVISIONS[0]  # 5 mm: the depth of the elements behind the end faces
#: The shortest time step those elements can follow: 0.30 s for steel.
CRITICAL = DEPTH**2 * STEEL.density * STEEL.specific_heat / (6.0 * STEEL.conductivity)
START, HOT = 293.15, 373.15


def faces(*names):
    return FacesById(ids=[BOX_FACES[n] for n in names])


def heated(thermal, step: float, n_steps: int = 8, **more) -> StudySpec:
    return StudySpec(**{"name": "heated bar", "type": "thermal", "geometry_id": "geo_1",
                        "materials": [MaterialAssignment(bodies=BodiesById(ids=[1]), material=STEEL)], "thermal": thermal,
                        "thermal_options": ThermalOptions(transient=True, initial_temperature=START),
                        "transient": TransientOptions(duration=n_steps * step, initial_increment=step), **more})


def held_hot() -> list:
    return [FixedTemperature(faces=faces("x0"), temperature=HOT)]


def warning(card):
    return next((c for c in card.checks if c.name == TEMPERATURE_RANGE), None)


@pytest.fixture(scope="module")
def mesh():
    return box_mesh(SIZE, DIVISIONS)


# ----------------------------------------------------------------------------- the run of the first-use finding, small
def test_a_time_step_too_short_for_the_elements_is_a_warning_with_its_cause_and_both_ways_out(mesh):
    """Start 20 degC, one end held at 100 degC, steps of a tenth of what the elements can follow: 17.5 degC is reported."""
    step = 0.1 * CRITICAL
    result = run_study(mesh, heated(held_hot(), step), MATERIALS, backend="inhouse")
    lowest = result.summary["min_temperature_over_time"]
    assert lowest < START - 2.0  # the fault itself: a part that is only heated, 2.5 K below its start
    card = result.confidence
    found = warning(card)
    assert found is not None and found.status == "warn" and card.status == "warn"
    assert found.value == pytest.approx(START - lowest, rel=1e-9) and found.unit == "K"
    assert found.limit == pytest.approx(1e-5 * HOT)
    text = found.message
    assert text.startswith(f"The lowest temperature of the run is {lowest - 273.15:.4g} degC (time ")
    assert "below the lowest of its start and boundary values (20 degC, the start temperature)" in text
    assert "it is an error of the time stepping, not a temperature the part has" in text
    # the cause, with the numbers of this run
    assert ("The cause: the time step of 30.1 ms is shorter than about 301 ms, which is h^2 rho c / (6 k) for the 5 mm deep "
            f"elements at face {BOX_FACES['x0']}.") in text
    # both ways out
    assert text.endswith("Two ways out: a longer first time step (transient.initial_increment of 301 ms or more), or smaller "
                         "elements at that face (about 1.58 mm deep for a step of 30.1 ms).")
    assert found.details["critical_step"] == pytest.approx(CRITICAL, rel=1e-9) and found.details["element_size"] == pytest.approx(DEPTH)
    assert found.details["smaller_size"] == pytest.approx(DEPTH * np.sqrt(0.1), rel=1e-9)
    assert found.details["low_limit"] == START and found.details["high_limit"] == HOT
    assert check_title(TEMPERATURE_RANGE) == "Temperature range" and "- The lowest temperature of the run is" in card_text(card)


@pytest.mark.parametrize("factor", [1.0, 4.0])
def test_a_time_step_that_the_elements_can_follow_gets_no_warning(mesh, factor):
    result = run_study(mesh, heated(held_hot(), factor * CRITICAL), MATERIALS, backend="inhouse")
    assert result.summary["min_temperature_over_time"] > START - 1e-9  # the same engine, the same capacity matrix: no swing
    assert warning(result.confidence) is None
    found = temperature_range_evidence(mesh, heated(held_hot(), factor * CRITICAL), MATERIALS, result)
    assert found.available and found.checks() == [] and found.time_step == pytest.approx(factor * CRITICAL)


def test_the_ways_out_work(mesh):
    """What the warning advises removes it: the longer step on this mesh, and elements of the advised depth for the short step."""
    short = 0.1 * CRITICAL
    assert warning(run_study(mesh, heated(held_hot(), short), MATERIALS, backend="inhouse").confidence) is not None
    assert warning(run_study(mesh, heated(held_hot(), CRITICAL), MATERIALS, backend="inhouse").confidence) is None
    fine = box_mesh(SIZE, (96, 2, 2))  # 1.56 mm deep, just under the advised 1.58 mm
    assert warning(run_study(fine, heated(held_hot(), short), MATERIALS, backend="inhouse").confidence) is None


# ----------------------------------------------------------------------------- what bounds the temperatures
def test_a_source_opens_the_side_it_pushes_to_and_no_other(mesh):
    film = Convection(faces=faces("x1"), coefficient=100.0, ambient_temperature=START)
    step = 0.1 * CRITICAL
    # 50 W into one end: the part may get as warm as it likes, but not colder than its start
    study = heated([HeatFlow(faces=faces("x0"), power=50.0), film], step)
    result = run_study(mesh, study, MATERIALS, backend="inhouse")
    found = temperature_range_evidence(mesh, study, MATERIALS, result)
    assert found.low_limit == START and found.high_limit is None and found.highest > START + 10.0
    text = warning(result.confidence).message
    assert "K below the lowest of its start and boundary values (20 degC, the start temperature)" in text and "above the highest" not in text
    assert "percent of the" not in text  # no span to compare with when one side is open
    # 50 W out of the same end: the mirror image, and the low temperatures of a cooled part are no finding
    study = heated([HeatFlow(faces=faces("x0"), power=-50.0), film], step)
    result = run_study(mesh, study, MATERIALS, backend="inhouse")
    found = temperature_range_evidence(mesh, study, MATERIALS, result)
    assert found.low_limit is None and found.high_limit == START and found.lowest < START - 10.0
    text = warning(result.confidence).message
    assert "K above the highest of its start and boundary values (20 degC, the start temperature)" in text and "below the lowest" not in text


def test_the_range_is_that_of_the_start_and_of_every_boundary_value(mesh):
    thermal = [FixedTemperature(faces=faces("x0"), temperature=HOT), Convection(faces=faces("x1"), coefficient=10.0, ambient_temperature=283.15),
               Radiation(faces=faces("y0"), emissivity=0.8, ambient_temperature=263.15)]
    study = heated(thermal, 4.0 * CRITICAL, n_steps=2)
    result = run_study(mesh, study, MATERIALS, backend="inhouse", confidence=False)
    found = temperature_range_evidence(mesh, study, MATERIALS, result)
    assert (found.low_limit, found.high_limit) == (263.15, HOT)
    assert found.low_from == f"the surroundings that face {BOX_FACES['y0']} radiates to"
    assert found.high_from == f"the temperature that face {BOX_FACES['x0']} is held at"
    # a load history that changes sign opens both sides; one that stays positive only the upper
    both = study.model_copy(update={"thermal": [*thermal, InternalHeat(power=5.0, amplitude="swing")],
                                    "amplitudes": [Amplitude(name="swing", points=[(0.0, 1.0), (1.0, -1.0)])]})
    found = temperature_range_evidence(mesh, both, MATERIALS, result)
    assert found.low_limit is None and found.high_limit is None and found.checks() == []
    up = both.model_copy(update={"amplitudes": [Amplitude(name="swing", points=[(0.0, 0.0), (1.0, 2.0)])]})
    found = temperature_range_evidence(mesh, up, MATERIALS, result)
    assert found.low_limit == 263.15 and found.high_limit is None


def test_only_a_transient_heat_run_of_its_own_conditions_is_judged(mesh):
    steady = heated(held_hot(), CRITICAL).model_copy(update={"thermal_options": ThermalOptions(transient=False, initial_temperature=START)})
    result = run_study(mesh, steady, MATERIALS, backend="inhouse")
    assert temperature_range_evidence(mesh, steady, MATERIALS, result) is None and warning(result.confidence) is None
    study = heated(held_hot(), 0.1 * CRITICAL)
    result = run_study(mesh, study, MATERIALS, backend="inhouse", confidence=False)
    assert warning(card_for_result(mesh, study, MATERIALS, result)) is not None
    assert warning(card_for_result(mesh, study, MATERIALS, result, skip=[TEMPERATURE_RANGE])) is None  # left out on request
    bare = dataclasses.replace(result, steps=[dataclasses.replace(s, node_fields={}) for s in result.steps])
    assert temperature_range_evidence(mesh, study, MATERIALS, bare) is None  # no temperatures, nothing to judge
    broken = dataclasses.replace(result, steps=[dataclasses.replace(result.steps[-1], node_fields={
        "temperature": np.full(mesh.n_nodes, np.nan)})])
    assert not temperature_range_evidence(mesh, study, MATERIALS, broken).available


# ----------------------------------------------------------------------------- the gate
def test_round_off_is_no_finding_and_a_swing_is():
    assert DEFAULTS.temperature_range_round_off == 1e-5
    inside = temperature_range_gate(293.15, 373.15, 293.15, 373.15)
    assert inside.status == "pass" and inside.message == ("Every temperature of the run is not below 20 degC and not above 100 degC, "
                                                          "as its start and boundary values allow.")
    # a result file with six digits rounds 293.15 K by up to 1.5 mK: no finding
    assert temperature_range_gate(293.15 * (1.0 - 5e-6), 373.15 * (1.0 + 5e-6), 293.15, 373.15).status == "pass"
    assert temperature_range_gate(293.15 - 0.0037, 373.15, 293.15, 373.15).status == "pass"
    out = temperature_range_gate(293.15 - 0.0038, 373.15, 293.15, 373.15)
    assert out.status == "warn" and out.value == pytest.approx(0.0038) and out.limit == pytest.approx(0.0037315)
    strict = GateDefaults(temperature_range_round_off=1e-9)
    assert temperature_range_gate(293.15 - 1e-4, 373.15, 293.15, 373.15, defaults=strict).status == "warn"
    # an open side is not judged
    assert temperature_range_gate(100.0, 900.0, None, 373.15).status == "warn"
    assert temperature_range_gate(100.0, 373.15, None, 373.15).status == "pass"
    assert temperature_range_gate(100.0, 900.0, None, None).status == "pass"
    assert temperature_range_gate(float("nan"), 373.15, 293.15, 373.15).status == "fail"


def test_the_cause_is_named_only_when_the_numbers_show_it():
    short = temperature_range_gate(290.0, 373.15, 293.15, 373.15, time_step=0.002, critical_step=0.031, element_size=1.6e-3,
                                   smaller_size=0.41e-3, where="face 3", low_from="the start temperature", lowest_at="time 0.004 s, node 7")
    assert ("The cause: the time step of 2 ms is shorter than about 31 ms, which is h^2 rho c / (6 k) for the 1.6 mm deep "
            "elements at face 3.") in short.message
    assert "a longer first time step (transient.initial_increment of 31 ms or more)" in short.message
    assert "or smaller elements at that face (about 0.41 mm deep for a step of 2 ms)." in short.message
    assert "3.15 K below the lowest of its start and boundary values (20 degC, the start temperature), 3.9 percent of the 80 K" in short.message
    # a step that is long enough for the elements at the driven faces: the cause is not claimed, the rule and both ways out are said
    long = temperature_range_gate(293.0, 373.15, 293.15, 373.15, time_step=0.2, critical_step=0.031, element_size=1.6e-3, where="face 3")
    assert long.status == "warn" and "The cause:" not in long.message
    assert ("The usual cause is a temperature that changes steeply within one element: behind a face whose temperature or heat flow "
            "jumps, when the time step is shorter than about h^2 rho c / (6 k) for the element depth h there (here about 31 ms for "
            "the 1.6 mm deep elements at face 3; the time step of this run was 200 ms).") in long.message
    assert long.message.endswith("Two ways out: a longer first time step (transient.initial_increment), or smaller elements where the "
                                 "temperature changes steeply.")
    # nothing known about the elements or the step: the rule alone
    bare = temperature_range_gate(293.15, 380.0, 293.15, 373.15)
    assert "The highest temperature of the run is 106.9 degC, 6.85 K above the highest of its start and boundary values (100 degC)" in bare.message
    assert "for the element depth h there. Two ways out:" in bare.message
    both = temperature_range_gate(290.0, 380.0, 293.15, 373.15)
    assert "below the lowest" in both.message and "; the highest temperature of the run is" in both.message and both.value == pytest.approx(6.85)


# ----------------------------------------------------------------------------- a run with BDF2 (solver.extra heat_time_scheme)
def slab(scheme: str, steps_of: float, deep: int = 16, n_steps: int = 12, **extra):
    """A steel slab 0.1 m deep at 300 K whose face x0 is held at 400 K, in equal steps of ``steps_of`` times L^2 / alpha (722 s)."""
    metal = Material(name="metal", youngs_modulus=210e9, poisson_ratio=0.3, density=7850.0, conductivity=50.0, specific_heat=460.0)
    step = steps_of * 0.1**2 * 7850.0 * 460.0 / 50.0
    spec = StudySpec(name="slab", type="thermal", materials=[MaterialAssignment(bodies=BodiesById(ids=[1]), material=metal)],
                     thermal=[FixedTemperature(faces=faces("x0"), temperature=400.0)],
                     thermal_options=ThermalOptions(transient=True, initial_temperature=300.0),
                     transient=TransientOptions(duration=n_steps * step, initial_increment=step),
                     solver=SolverOptions(extra={"heat_time_scheme": scheme, **extra}))
    result = run_study(box_mesh((0.1, 0.02, 0.02), (deep, 1, 1)), spec, {1: metal}, backend="inhouse")
    return result, result.summary["max_temperature_over_time"] - 400.0


def test_a_bdf2_run_that_passes_the_wall_temperature_is_told_what_bdf2_does_and_what_helps():
    """BDF2 with steps of L^2 / alpha takes the far face 0.97 K above the wall that heats it: no short step, no steep change.

    The warning used to give only the cause and the ways out of a step too short for the elements (a longer first time
    step, smaller elements). Neither takes this away, measured below. It names BDF2 first now, and what it advises for
    it works: a shorter step, or backward Euler. A time step that adapts is not advised: its first steps are so short
    here that the elements swing below the start, which is the other cause, with either scheme.
    """
    result, above = slab("bdf2", 1.0)
    found = warning(result.confidence)
    assert above == pytest.approx(0.972, abs=0.002) and found is not None and found.status == "warn"  # 400.972 K
    text = found.message
    assert "0.972 K above the highest of its start and boundary values (126.9 degC, the temperature that face 1 is held at)" in text
    assert "it is an error of the time stepping, not a temperature the part has. Two causes are known. The first is the scheme" in text
    assert ("the scheme of this run, BDF2 (solver.extra heat_time_scheme): it can take a temperature past the value it is heading "
            "for, by a percent or two of a sudden change, when the time step is near the time the part needs to follow that change. "
            "A longer time step or smaller elements do not take that away; a shorter time step does (transient.initial_increment), "
            "and so does backward Euler, the default of heat_time_scheme, which never passes such a value.") in text
    # the other cause stays named, with the numbers that show it is not the one here: 722 s against 470 ms
    assert ("The second is a temperature that changes steeply within one element: behind a face whose temperature or heat flow jumps, "
            "when the time step is shorter than about h^2 rho c / (6 k) for the element depth h there (here about 470 ms for the "
            "6.25 mm deep elements at face 1; the time step of this run was 722 s). The ways out of that one: a longer first time "
            "step (transient.initial_increment), or smaller elements where the temperature changes steeply.") in text
    assert text.endswith("or smaller elements where the temperature changes steeply.") and "adaptive_time_step" not in text
    assert found.details["time_scheme"] == "bdf2" and found.details["time_step"] == pytest.approx(722.2)
    # what the warning said before does not help
    longer, finer = slab("bdf2", 2.0), slab("bdf2", 1.0, deep=32)
    assert longer[1] == pytest.approx(0.535, abs=0.002) and finer[1] == pytest.approx(0.972, abs=0.002)
    assert warning(longer[0].confidence) is not None and warning(finer[0].confidence) is not None
    # the two ways out it names for BDF2 do
    shorter, euler = slab("bdf2", 0.2, n_steps=60), slab("backward_euler", 1.0)
    for run, over in (shorter, euler):
        assert over < 1e-9 and warning(run.confidence) is None  # measured: nothing above the wall
    # a time step that adapts leaves 0.008 K above the wall, and swings 4.7 K below the start in its first steps (4 ms,
    # against the 470 ms the elements can follow); backward Euler with a step that adapts does the same, 4.5 K
    adapts = {scheme: slab(scheme, 1.0, adaptive_time_step=True) for scheme in ("bdf2", "backward_euler")}
    below = {scheme: 300.0 - run.summary["min_temperature_over_time"] for scheme, (run, _) in adapts.items()}
    print(f"[measured] above the wall: BDF2 {above:.4f} K; twice the step {longer[1]:.4f} K; twice the elements {finer[1]:.4f} K; a "
          f"fifth of the step {shorter[1]:.2e} K; backward Euler {euler[1]:.2e} K; a step that adapts {adapts['bdf2'][1]:.2e} K above "
          f"({adapts['bdf2'][0].summary['n_steps']} steps) and {below['bdf2']:.2f} K below the start (backward Euler {below['backward_euler']:.2f} K)")
    assert 0.004 < adapts["bdf2"][1] < 0.02 and below["bdf2"] == pytest.approx(4.73, abs=0.05) and below["backward_euler"] == pytest.approx(4.51, abs=0.05)
    assert all(warning(run.confidence) is not None for run, _ in adapts.values())


def test_a_bdf2_run_with_a_step_too_short_for_the_elements_gets_the_words_of_the_short_step():
    """Below ``h^2 rho c / (6 k)`` BDF2 swings below the start as backward Euler does: its first steps are backward Euler."""
    below = {}
    for scheme in ("backward_euler", "bdf2"):
        result, _ = slab(scheme, 0.1 * (0.1 / 16) ** 2 / (6.0 * 0.1**2))  # a tenth of the 0.47 s the 6.25 mm elements can follow
        found = warning(result.confidence)
        below[scheme] = 300.0 - result.summary["min_temperature_over_time"]
        assert found is not None and "The cause: the time step of 47 ms is shorter than about 470 ms" in found.message
        assert found.message.endswith("or smaller elements at that face (about 1.98 mm deep for a step of 47 ms).")
        assert "BDF2" not in found.message
        assert ("time_scheme" in found.details) is (scheme == "bdf2")  # a run with the default scheme has the details it had
    assert below["bdf2"] == pytest.approx(below["backward_euler"], rel=1e-9) and below["bdf2"] == pytest.approx(3.44, abs=0.01)
    # the gate alone: the scheme changes the words only where the short step is not shown to be the cause
    short = temperature_range_gate(290.0, 373.15, 293.15, 373.15, time_step=0.002, critical_step=0.031)
    assert temperature_range_gate(290.0, 373.15, 293.15, 373.15, time_step=0.002, critical_step=0.031, time_scheme="bdf2").message == short.message
    plain = temperature_range_gate(293.15, 374.0, 293.15, 373.15, time_step=0.2, critical_step=0.031)
    long = temperature_range_gate(293.15, 374.0, 293.15, 373.15, time_step=0.2, critical_step=0.031, time_scheme="bdf2")
    assert "BDF2" not in plain.message and " The usual cause is a temperature that changes steeply" in plain.message
    assert "Two causes are known. The first is the scheme of this run, BDF2" in long.message and "The usual cause" not in long.message
    assert long.message.endswith(plain.message[plain.message.index("a temperature that changes steeply"):].replace("Two ways out", "The ways out of that one"))
    bare = temperature_range_gate(293.15, 374.0, 293.15, 373.15, time_scheme="bdf2")  # nothing known of the step or the elements
    assert "The first is the scheme of this run, BDF2" in bare.message and "for the element depth h there. The ways out of that one:" in bare.message
