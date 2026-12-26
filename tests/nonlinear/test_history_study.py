"""Studies whose loads and supports follow a history, through the adapter of the in-house nonlinear solver.

Tests B7, B8, B10, B11 and B13 to B15 of research/synthesis/stream-1-load-history-design.md. The answers are compared with a superposition
of linear solves that is written out here, with the closed form of a bar, with proportional runs and with the one-dimensional return of
``history_cases``.
"""

import dataclasses
import json

import event_cases as ec
import history_cases as hc
import numpy as np
import pytest
import scipy.sparse.linalg as spla
import sphere_cases as sc
import tie_nl_cases as tc
from history_cases import ELASTIC, HARDENING, SY, E
from nonlinear_helpers import faces

from fea.core.errors import ConvergenceError, FeaError, InputError, NotSupportedError
from fea.core.geometry import BodiesById
from fea.core.materials import Material
from fea.core.study import (
    Contact,
    Displacement,
    Fixed,
    ForceLoad,
    Frictionless,
    Gravity,
    LinearTemperature,
    MomentLoad,
    NonlinearOptions,
    PressureLoad,
    StudyType,
    TemperatureChange,
    TemperatureFromResult,
    TransientOptions,
)
from fea.core.testing import box_mesh
from fea.fem import ties
from fea.fem.assembly import assemble_stiffness
from fea.fem.constraints import build_constraints
from fea.fem.loads import assemble_loads, temperature_change_field
from fea.nonlinear import LoadHistory, PiecewiseLinear, turning_points
from fea.nonlinear import study as adapter
from fea.nonlinear.study import plan_study, supported
from fea.nonlinear.timeline import EventLoads, Timeline, is_event

T = ec.DURATION
SIZE = (2.0, 1.0, 1.0)
AREA = SIZE[1] * SIZE[2]
BODY = BodiesById(ids=[1])
#: Steel that expands when it is heated.
WARM = ELASTIC.model_copy(update={"thermal_expansion": 12e-6})
#: Relative to the largest value of the event: the superposition and the bar are exact (gates B7 and B8).
EXACT_TOL = 1.0e-10
#: Two nonlinear elastic runs to the same loads, each converged to round-off (the gate of A3 and A4).
PATH_TOL = 1.0e-8


def _bar(divisions=(2, 1, 1)):
    return box_mesh(SIZE, divisions)


def _sliding():
    """Statically determinate supports of a bar along x: nothing resists its strains."""
    return [Frictionless(faces=faces(1)), Frictionless(faces=faces(3)), Frictionless(faces=faces(5))]


def _pull(stress: float, name: str | None = None) -> ForceLoad:
    return ForceLoad(faces=faces(2), vector=(stress * AREA, 0.0, 0.0), amplitude=name)


def _says(study, mesh=None):
    return supported(study, mesh=mesh)


# ------------------------------------------------------------------------------------------------------ the answers
@pytest.mark.parametrize("study_type", ec.EVENT_TYPES)
def test_b7_five_histories_at_once_are_the_superposition_of_five_linear_solves(study_type):
    mesh = _bar((3, 2, 2))
    ways = {"force": [(0.0, 0.0), (0.2 * T, 1.0), (0.6 * T, -0.5), (T, 0.3)], "weight": [(0.0, 1.0)], "push": [(0.0, 0.0), (0.7 * T, 1.0), (T, 0.4)],
            "heat": [(0.1 * T, 0.0), (0.4 * T, 1.0), (T, -1.0)]}
    loads = [ForceLoad(faces=faces(4), vector=(3e6, 5e6, -2e6), amplitude="force"), Gravity(acceleration=(0.0, 0.0, -9.81e3), amplitude="weight"),
             TemperatureChange(bodies=BODY, delta=60.0, amplitude="heat"),
             LinearTemperature(bodies=BODY, point=(0.0, 0.0, 0.0), temperature=313.15, gradient=(20.0, -15.0, 5.0))]  # no history: a ramp
    supports = [Fixed(faces=faces(1)), Displacement(faces=faces(2), ux=4e-4, uz=-1e-4, amplitude="push")]
    study = ec.event_study(WARM, supports, loads, study_type=study_type, amplitudes=[ec.amplitude(k, *v) for k, v in ways.items()], step=0.3,
                           output=0.25)
    result = ec.run(mesh, study)

    # by hand: one linear solve for each load and one for the moved face, added up with the factors
    materials = {1: WARM}
    K = assemble_stiffness(mesh, materials).tocsr()
    held = build_constraints(mesh, study)
    fixed, free = np.asarray(held.fixed_dofs), np.setdiff1d(np.arange(mesh.n_dof), held.fixed_dofs)
    solve = spla.splu(K[free][:, free].tocsc()).solve
    parts = []
    for load in loads:
        alone = study.model_copy(update={"loads": [load]})
        f = assemble_loads(mesh, alone, materials, load_field_change=temperature_change_field(mesh, alone))
        u = np.zeros(mesh.n_dof)
        u[free] = solve(f[free])
        parts.append((u, K @ u - f))
    u = np.array(held.u0)
    u[free] = solve(-(K[free][:, fixed] @ u[fixed]))
    parts.append((u, K @ u))

    def factor(name, t):
        if name is None:
            return t / T
        times, values = np.array(ways[name]).T
        return np.interp(t, times, values)

    names = [load.amplitude for load in loads] + ["push"]
    size_u, size_r = 0.0, 0.0
    off_u, off_r = 0.0, 0.0
    for step in result.steps:
        want_u, want_r = (sum(factor(name, step.value) * part[k] for name, part in zip(names, parts, strict=True)) for k in (0, 1))
        want_r[free] = 0.0
        size_u, size_r = max(size_u, np.abs(want_u).max()), max(size_r, np.abs(want_r).max())
        off_u = max(off_u, np.abs(step.node_fields["displacement"].reshape(-1) - want_u).max())
        off_r = max(off_r, np.abs(step.node_fields["reaction_force"].reshape(-1)[fixed] - want_r[fixed]).max())
        assert step.meta["load_factors"] == pytest.approx({
            "supports[1]": factor("push", step.value), "loads[0]": factor("force", step.value), "loads[1]": 1.0,
            "loads[2]": factor("heat", step.value), "loads[3]": step.value / T}, abs=1e-12)
    print(f"\nB7, {study_type}: displacement {off_u / size_u:.1e}, reaction {off_r / size_r:.1e} over {len(result.steps)} steps")
    assert off_u <= EXACT_TOL * size_u and off_r <= EXACT_TOL * size_r
    # every corner is a step of the result, and so is the end
    assert {point[0] for way in ways.values() for point in way if point[0] > 0.0} | {T} <= {step.value for step in result.steps}
    assert result.summary["load_histories"] == sorted(ways) and ec.status(result)["equilibrium"] == "pass"
    assert any("loads[1] do(es) not start at zero at time 0" in note for note in result.provenance.notes)


def test_b8_an_item_without_a_history_ramps_and_a_history_may_go_past_the_end_or_start_at_its_full_value():
    mesh = _bar()
    study = ec.event_study(ELASTIC, _sliding(), [_pull(20e6), _pull(30e6, "long"), _pull(5e6, "there")], amplitudes=[
        ec.amplitude("long", (0.0, 0.0), (8.0, 1.0), (16.0, -1.0)), ec.amplitude("there", (0.0, 1.0))], step=0.1, output=0.125)
    result = ec.run(mesh, study)
    off = 0.0
    for step in result.steps:
        t = step.value
        stress = 20e6 * t / T + 30e6 * (t / 8.0 if t <= 8.0 else 1.0 - (t - 8.0) / 4.0) + 5e6
        end = step.node_fields["displacement"][mesh.face_nodes(2), 0]
        off = max(off, np.abs(step.elem_fields["stress_ip"] - np.array([stress, 0, 0, 0, 0, 0])).max() / 55e6,
                  np.abs(end - stress / E * SIZE[0]).max() / (55e6 / E * SIZE[0]))
    print(f"\nB8: {off:.1e}")
    assert off <= EXACT_TOL
    assert [step.value for step in result.steps] == [1.5, 3.0, 4.5, 6.0, 7.5, 8.0, 9.0, 10.5, 12.0]
    notes = result.provenance.notes
    assert any("loads[0] name(s) no amplitude and grow(s) in proportion to time" in note for note in notes)
    assert any("amplitude 'long' has points after the end of the event (12 s): they are not used" in note for note in notes)
    assert any("loads[2] do(es) not start at zero" in note for note in notes)


@pytest.mark.parametrize("step", [0.1, 0.025])
def test_a_factor_that_falls_from_time_zero_is_warned_of_with_plasticity(step):
    """1.2 Y falling to zero: the bar sees only the load at the end of the first increment, 1.2 (1 - step) Y. By hand peeq = (stress - Y) / H."""
    H = (HARDENING.plastic_curve[1][0] - SY) / HARDENING.plastic_curve[1][1]
    falls = ec.amplitude("falls", (0.0, 1.2), (T, 0.0))
    result = ec.run(_bar(), ec.event_study(HARDENING, _sliding(), [_pull(SY, "falls")], amplitudes=[falls], step=step, output=0.25), controls=hc.TIGHT)
    seen = 1.2 * (1.0 - step)
    peeq = result.steps[-1].elem_fields["plastic_strain_ip"]
    assert np.abs(peeq - (seen - 1.0) * SY / H).max() <= 1e-10
    check = next(c for c in result.checks if c.name == "load_at_time_zero")
    assert check.status == "warn" and check.details["first_increment_ends"] == pytest.approx(step * T)
    assert check.details["factors"] == {"loads[0]": pytest.approx([1.2, seen])}
    assert any(f"loads[0] has 1.2 at time 0 and {seen:.6g} at {step * T:.6g} s" in note for note in result.provenance.notes)
    # an elastic part forgets the load: the note stays, the warning does not
    result = ec.run(_bar(), ec.event_study(ELASTIC, _sliding(), [_pull(SY, "falls")], amplitudes=[falls], step=step, output=0.25))
    assert "load_at_time_zero" not in ec.status(result) and any("loads[0] has 1.2 at time 0" in note for note in result.provenance.notes)


def test_which_factors_are_passed_over_in_the_first_increment():
    ways = {"constant": [(0.0, 1.0)], "grows": [(0.0, 0.5), (T, 1.0)], "falls": [(0.0, -1.0), (T, 0.0)], "turns": [(0.0, 0.5), (0.1 * T, -2.0)],
            "late": [(0.0, 0.0), (T, 1.0)]}
    study = ec.event_study(HARDENING, _sliding(), [_pull(1e6, name) for name in ways], amplitudes=[ec.amplitude(k, *v) for k, v in ways.items()],
                           output=0.25)
    timeline = Timeline(study)
    assert timeline.first_end() == pytest.approx(0.1)  # the corner of "turns" comes before the first increment of 0.25
    found = timeline.passed_over(0.1)
    assert found == {"loads[2]": pytest.approx((-1.0, -0.9)), "loads[3]": pytest.approx((0.5, -2.0))}


@pytest.mark.parametrize("seconds", [0.25 * T, 0.6 * T])
def test_turning_loads_with_a_history_each_act_with_their_factor_of_the_moment(seconds):
    """Two follower pressures and a moment at large deformation: an elastic part does not remember, so a proportional run to the same loads ends there."""
    mesh = box_mesh((4.0, 1.0, 1.0), (4, 1, 1))
    loads = [PressureLoad(faces=faces(6), magnitude=1.0e8, amplitude="p"), PressureLoad(faces=faces(4), magnitude=-8.0e7, amplitude="q"),
             MomentLoad(faces=faces(2), vector=(2e7, 5e7, 0.0), amplitude="m")]
    ways = {"p": [(0.0, 0.0), (0.25 * T, 1.0), (T, 0.0)], "q": [(0.0, 0.0), (0.6 * T, 1.0), (T, 1.0)], "m": [(0.1 * T, 0.0), (0.6 * T, -1.0), (T, 0.5)]}
    options = {"nonlinear": {"large_deformation": True}, "step": 0.1}
    event = ec.run(mesh, ec.event_study(ELASTIC, [Fixed(faces=faces(1))], loads, amplitudes=[ec.amplitude(k, *v) for k, v in ways.items()], output=0.5,
                                        **options), controls=hc.TIGHT)
    step = ec.at_time(event, seconds)
    now = [step.meta["load_factors"][f"loads[{k}]"] for k in range(3)]
    assert len({round(f, 3) for f in now}) == 3
    scaled = [load.model_copy(update={"amplitude": None, **({"vector": tuple(f * v for v in load.vector)} if load.kind == "moment" else
                                                           {"magnitude": f * load.magnitude})}) for load, f in zip(loads, now, strict=True)]
    single = ec.event_study(ELASTIC, [Fixed(faces=faces(1))], scaled, study_type="nonlinear_static", **options)
    assert not is_event(single)
    reference = ec.run(mesh, single, controls=hc.TIGHT).steps[-1]
    apart = max(ec.largest_apart(step.node_fields["displacement"], reference.node_fields["displacement"]),
                ec.largest_apart(step.elem_fields["stress_ip"], reference.elem_fields["stress_ip"]))
    print(f"\nturning loads at {seconds:g} s, factors {now}: {apart:.1e}, largest displacement {np.abs(reference.node_fields['displacement']).max():.3f}")
    assert apart <= PATH_TOL and np.abs(reference.node_fields["displacement"]).max() > 0.05
    assert ec.status(event)["equilibrium"] == "pass"


@pytest.mark.parametrize("method", ties.METHODS)
@pytest.mark.parametrize("study_type", ec.EVENT_TYPES)
def test_b13_a_tied_study_with_a_moved_face_goes_to_and_fro(study_type, method):
    top, way = 6e-3, (1.0, -1.0, 0.5, 0.0)
    mesh = tc.two_blocks()
    supports = [Frictionless(faces=faces(1, 7)), Frictionless(faces=faces(3, 9)), Frictionless(faces=faces(5)),
                Displacement(faces=faces(tc.LOWER_TOP), uz=top * tc.HEIGHT, amplitude="to and fro"),
                Displacement(faces=faces(12), uz=2.0 * top * tc.HEIGHT, amplitude="to and fro")]
    plain = tc.tie_study(supports[:3], material=HARDENING, plasticity=True, increment=0.05)
    study = tc.asking_for_ties(plain, method, nl_tie_dependent="b").model_copy(update={
        "type": StudyType(study_type), "supports": supports, "transient": TransientOptions(duration=T, output_interval=0.25 * T),
        "amplitudes": [ec.amplitude("to and fro", (0.0, 0.0), *((0.25 * (k + 1) * T, f) for k, f in enumerate(way)))]})
    study = type(study).model_validate(study.model_dump())
    assert _says(study, mesh) == (True, "")
    result = ec.run(mesh, study, controls=hc.TIGHT)
    stress, peeq = hc.uniaxial_stress_path(top * np.array(way))
    assert [step.value for step in result.steps] == [3.0, 6.0, 9.0, 12.0]
    off = 0.0
    for k, step in enumerate(result.steps):
        off = max(off, np.abs(step.elem_fields["stress_ip"] - np.array([0, 0, stress[k], 0, 0, 0])).max() / SY,
                  np.abs(step.elem_fields["plastic_strain_ip"] - peeq[k]).max())
    print(f"\nB13, {study_type}, {method}: {off:.1e}")
    assert off <= 1e-8
    assert result.summary["tie"]["moved_masters"] is True and result.summary["ties"][0]["method"] == method
    assert result.summary["study_type"] == study_type and ec.status(result)["equilibrium"] == "pass"


# ------------------------------------------------------------------------------------------------ results and checks
def test_the_steps_and_the_summary_speak_of_time_and_the_study_is_stored_as_it_was_given():
    mesh = _bar()
    study = ec.event_study(HARDENING, _sliding(), [_pull(1.2 * SY, "pull"), _pull(0.1 * SY)], amplitudes=[ec.amplitude("pull", *ec.UP_AND_DOWN)],
                           step=0.1, output=0.25)
    seen = []
    result = ec.run(mesh, study, progress=lambda fraction, message: seen.append(fraction))
    assert [step.kind for step in result.steps] == ["time"] * 4 and [step.value for step in result.steps] == [3.0, 6.0, 9.0, 12.0]
    assert [step.label for step in result.steps] == ["time 3 s", "time 6 s", "time 9 s", "time 12 s"]
    assert result.steps[0].meta["time"] == 3.0 and result.steps[0].meta["event_fraction"] == 0.25
    assert result.steps[2].meta["load_factors"] == {"loads[0]": 0.5, "loads[1]": 0.75}
    summary = json.loads(json.dumps(result.summary))
    assert summary["study_type"] == result.provenance.study_type == "quasi_static"
    assert summary["times"] == [3.0, 6.0, 9.0, 12.0] and summary["duration"] == summary["target"] == T
    assert summary["load_histories"] == ["pull"] and "load_factors_reached" not in summary and summary["load_factor"] == 1.0
    # the headline is the last step; the worst of the event is at its peak
    assert summary["max_von_mises_ip"] == pytest.approx(0.1 * SY, rel=1e-6)
    assert summary["peak_von_mises_ip"] == pytest.approx(1.25 * SY, rel=1e-6) and summary["peak_von_mises_ip_time"] == 6.0
    assert summary["peak_displacement"] > summary["max_displacement"] and summary["peak_displacement_time"] == 6.0
    assert result.study == study.model_dump(mode="json")
    assert seen == sorted(seen) and seen[-1] <= 1.0
    statuses = ec.status(result)
    assert statuses["nonlinear_converged"] == statuses["equilibrium"] == statuses["rigid_body_restraint"] == "pass"


def test_without_output_times_a_nonlinear_static_event_keeps_every_increment():
    mesh = _bar()
    parts = (HARDENING, _sliding(), [_pull(1.2 * SY, "pull")])
    way = [ec.amplitude("pull", *ec.UP_AND_DOWN)]
    result = ec.run(mesh, ec.event_study(*parts, study_type="nonlinear_static", amplitudes=way, step=0.2, extra={"nl_load_points": [0.75]}))
    assert result.summary["n_steps"] == result.summary["increments"] and {6.0, 9.0, 12.0} <= set(result.summary["times"])
    assert any("nl_load_points are fractions of the event, not times" in note for note in result.provenance.notes)
    # one state less for every second increment: allowed here, where no times are asked for
    thinned = ec.run(mesh, ec.event_study(*parts, study_type="nonlinear_static", amplitudes=way, step=0.2, extra={"nl_output_every": 2}))
    assert thinned.summary["n_steps"] < thinned.summary["increments"] and thinned.steps[-1].value == T
    # a quasi_static event without an output interval has the twenty even times of the CalculiX path
    even = ec.run(mesh, ec.event_study(*parts, amplitudes=way, step=0.2))
    assert even.summary["times"] == pytest.approx([0.05 * k * T for k in range(1, 21)])


def test_a_limit_of_increments_below_the_result_times_is_raised_and_the_first_increment_can_be_a_time():
    mesh = _bar()
    study = ec.event_study(ELASTIC, _sliding(), [_pull(1e8)], step=1.0, output=0.1, nonlinear={"max_increments": 5}, transient={"initial_increment": 0.6})
    result = ec.run(mesh, study)
    assert result.summary["completed"] is True and result.summary["increments"] >= 10
    assert any("nonlinear.max_increments (5) was raised to 20" in note for note in result.provenance.notes)
    assert result.summary["increment_history"][0]["load_factor"] == pytest.approx(0.05)
    damped = study.model_copy(update={"transient": study.transient.model_copy(update={"rayleigh_beta": 1e-4})})
    assert any("Rayleigh damping was not used" in note for note in ec.run(mesh, damped).provenance.notes)


def test_a_study_without_a_history_is_no_event_even_with_a_duration():
    study = ec.event_study(ELASTIC, _sliding(), [_pull(1e8)], study_type="nonlinear_static", step=0.5)
    plain = study.model_copy(update={"transient": None})
    mesh = _bar()
    a, b = ec.run(mesh, study), ec.run(mesh, plain)
    assert not is_event(study) and [(s.kind, s.value, s.label) for s in a.steps] == [(s.kind, s.value, s.label) for s in b.steps]
    assert a.steps[-1].kind == "increment" and a.summary["load_factors_reached"] == [0.5, 1.0] and "times" not in a.summary
    assert np.array_equal(a.steps[-1].node_fields["displacement"], b.steps[-1].node_fields["displacement"])
    assert a.provenance.notes == b.provenance.notes


def test_b10_equilibrium_is_judged_by_the_largest_load_of_the_event():
    mesh = _bar((3, 2, 2))
    study = ec.event_study(HARDENING, _sliding(), [_pull(1.3 * SY, "pull")], amplitudes=[ec.amplitude("pull", *ec.UP_AND_DOWN)], step=0.1, output=0.5)
    result = ec.run(mesh, study)
    check = next(c for c in result.checks if c.name == "equilibrium")
    reactions = np.abs(result.steps[-1].node_fields["reaction_force"]).max()
    assert check.status == "pass" and reactions < 1e-6 * 1.3 * SY * AREA  # nothing is left but round-off
    assert check.details["reference"] == pytest.approx(1.3 * SY * AREA, rel=1e-3) and check.details["time"] == T

    timeline = Timeline(study)
    loads = adapter._event_loads(mesh, timeline, {1: HARDENING}, plan_study(study))
    peak = ec.at_time(result, 0.5 * T)
    applied, *corners = loads.applied(peak.node_fields["displacement"], [0.5, *timeline.corners])

    def verdict(step, force, fraction):
        return adapter._equilibrium_check(mesh, step, force, False, event=(fraction, corners)).status

    # the gate of the platform warns above 0.1 % and fails above 1 % of the reference: one percent more load is just below that
    assert verdict(peak, applied, 0.5) == "pass"
    assert verdict(peak, 1.01 * applied, 0.5) == "warn" and verdict(peak, 1.02 * applied, 0.5) == "fail"
    # the same share of the peak left on an unloaded part is found as well
    assert verdict(result.steps[-1], 0.002 * applied, 1.0) == "warn" and verdict(result.steps[-1], 0.02 * applied, 1.0) == "fail"


@pytest.mark.parametrize("part", [1e-2, 3e-5, 1e-6])
def test_a_small_load_beside_a_large_force_of_the_run_is_still_checked(part, monkeypatch):
    """A bar held at one end and heated by 100 K, pulled with ``part`` of the force that the heat needs there: a reaction that is missing, halved or
    doubled fails, as it does without the heat."""
    seen, original = {}, adapter._equilibrium_check

    def watched(mesh, step, applied, deformed, **more):
        seen.update(step=step, applied=applied, more=more)
        return original(mesh, step, applied, deformed, **more)

    monkeypatch.setattr(adapter, "_equilibrium_check", watched)
    mesh, heat = _bar((3, 2, 2)), TemperatureChange(bodies=BODY, delta=100.0)

    def run(*loads):
        return ec.run(mesh, ec.event_study(WARM, [Fixed(faces=faces(1))], [heat, *loads], study_type="nonlinear_static", step=1.0).model_copy(update={"transient": None}))

    run()
    scale = seen["more"]["scale"]
    result = run(_pull(part * scale / AREA))
    check = next(c for c in result.checks if c.name == "equilibrium")
    step, more = seen["step"], seen["more"]
    reaction = step.node_fields["reaction_force"]
    print(f"\n{part:g} of {scale:.3g} N, residual {more['residual']:.1e}: {check.message}")
    assert check.status == "pass" and "too small" not in check.message

    def verdict(factor):
        wrong = dataclasses.replace(step, node_fields={**step.node_fields, "reaction_force": factor * reaction})
        return original(mesh, wrong, seen["applied"], False, **more).status

    assert [verdict(factor) for factor in (0.0, 0.5, 1.0, 2.0)] == ["fail", "fail", "pass", "fail"]


def _watched(monkeypatch, mesh, study):
    """A result, its equilibrium check, and a function that repeats the check with the reactions times a factor."""
    seen, original = {}, adapter._equilibrium_check

    def watched(mesh, step, applied, deformed, **more):
        seen.update(step=step, applied=applied, deformed=deformed, more=more)
        return original(mesh, step, applied, deformed, **more)

    with monkeypatch.context() as patch:
        patch.setattr(adapter, "_equilibrium_check", watched)
        result = ec.run(mesh, study)
    check = next(c for c in result.checks if c.name == "equilibrium")

    def again(factor, everywhere=False):
        step, more = seen["step"], dict(seen["more"])
        reaction = step.node_fields["reaction_force"]
        if everywhere and more["event"] is not None:  # wrong in every step, and not in the last one alone
            more["event"] = (more["event"][0], [factor * force if force.shape == reaction.shape else force for force in more["event"][1]])
        wrong = dataclasses.replace(step, node_fields={**step.node_fields, "reaction_force": factor * reaction})
        return original(mesh, wrong, seen["applied"], seen["deformed"], **more)

    return result, check, again, seen["more"]


SQUEEZED = [Fixed(faces=faces(1)), Frictionless(faces=faces(2))]


@pytest.mark.parametrize("squeeze", ["heat", "movement"])
@pytest.mark.parametrize("part", [1e-2, 1e-3, 3e-5])
def test_a_small_load_beside_supports_that_press_against_each_other(part, squeeze, monkeypatch):
    """An event in which a bar is held at both ends and heated, or squeezed between them, and then pulled aside with ``part`` of the force between the
    supports. That force balances itself, so it is no measure of the reaction to the small load: missing, halved or doubled must fail. Measured by the
    largest reaction of the event, a doubled one passed with less than 0.1 percent."""
    mesh, ramp = _bar((3, 2, 2)), ec.amplitude("squeeze", (0.0, 0.0), (6.0, 1.0), (T, 1.0))
    aside, strain = ec.amplitude("aside", (0.0, 0.0), (6.0, 0.0), (T, 1.0)), WARM.thermal_expansion * 100.0
    if squeeze == "heat":
        supports, loads = SQUEEZED, [TemperatureChange(bodies=BODY, delta=100.0, amplitude="squeeze")]
    else:
        supports, loads = [Fixed(faces=faces(1)), Displacement(faces=faces(2), ux=-strain * SIZE[0], amplitude="squeeze")], []
    size = part * E * strain * AREA
    side = ForceLoad(faces=faces(4), vector=(0.0, size, 0.0), amplitude="aside")
    result, check, again, more = _watched(monkeypatch, mesh, ec.event_study(WARM, supports, [*loads, side], amplitudes=[ramp, aside], step=0.25))
    print(f"\n{size:.4g} N aside, residual {more['residual']:.1e}: {check.message}")
    assert check.status == "pass" and "too small" not in check.message and check.details["reference"] == pytest.approx(size, rel=1e-6)
    for everywhere in (False, True):
        assert [again(factor, everywhere).status for factor in (0.0, 0.5, 1.0, 2.0)] == ["fail", "fail", "pass", "fail"]


def test_a_load_of_an_event_that_cannot_be_checked_is_said(monkeypatch):
    """The same with a load at the round-off of the forces between the supports: measured by the largest of the event, and said to be out of sight."""
    mesh, strain = _bar((3, 2, 2)), WARM.thermal_expansion * 100.0
    side = ForceLoad(faces=faces(4), vector=(0.0, 1e-11 * E * strain * AREA, 0.0))
    study = ec.event_study(WARM, SQUEEZED, [TemperatureChange(bodies=BODY, delta=100.0, amplitude="squeeze"), side],
                           amplitudes=[ec.amplitude("squeeze", (0.0, 0.0), (T, 1.0))], step=0.5)
    _, check, _, _ = _watched(monkeypatch, mesh, study)
    assert check.status == "pass" and "too small beside the force of the run" in check.message and "would not show" in check.message
    assert check.details["reference_is"] == "the largest load or reaction of the event" and check.details["loads_and_reactions"] < 1e-8 * check.details["reference"]


def test_a_loose_run_cannot_judge_a_small_load(monkeypatch):
    """A bar held at both ends, heated far past yield in one increment with a loose tolerance, and pulled aside by 1.5e-4 of its yield force. The
    iteration left over as much as the load: that is no error of loads or reactions, and no pass."""
    hot = Material(name="hot", youngs_modulus=E, poisson_ratio=0.3, density=7800.0, plastic_curve=[(250e6, 0.0), (1.25e9, 1.0)], thermal_expansion=12e-6)
    mesh, size = box_mesh((0.04, 0.005, 0.005), (6, 2, 2)), 1.5e-4 * 250e6 * 0.005**2
    study = ec.event_study(hot, [Fixed(faces=faces(1, 2))], [TemperatureChange(bodies=BODY, delta=600.0), ForceLoad(faces=faces(4), vector=(0.0, size, 0.0))],
                           study_type="nonlinear_static", step=1.0, extra={"nl_residual_tolerance": 1e-4, "nl_correction_tolerance": 1.0})
    _, check, _, more = _watched(monkeypatch, mesh, study.model_copy(update={"transient": None}))
    print(f"\nresidual {more['residual']:.1e} of {more['scale']:.4g} N, load {size:.4g} N: {check.status}, {check.message}")
    assert check.status == "warn" and "converged too loosely to judge a load of" in check.message and "nl_residual_tolerance" in check.message


@pytest.mark.parametrize("event", [False, True])
def test_what_the_iteration_left_over_is_told_from_an_error(event, monkeypatch):
    """The same difference of loads and reactions, 2.6 percent of a load of 1.1e-4 of the force of the run, after a run that left 8.6e-6 of that force
    over and after one that left nothing. An error of the size of the load is found after both."""
    mesh, original = _bar((3, 2, 2)), adapter._equilibrium_check
    size = 1.1e-4 * E * WARM.thermal_expansion * 100.0 * AREA
    study = ec.event_study(WARM, SQUEEZED, [TemperatureChange(bodies=BODY, delta=100.0), ForceLoad(faces=faces(4), vector=(0.0, size, 0.0))], step=1.0)
    loose = {}
    monkeypatch.setattr(adapter, "_equilibrium_check", lambda *args, **more: original(*args, **{**more, **loose}))
    _, check, again, _ = _watched(monkeypatch, mesh, study if event else study.model_copy(update={"type": StudyType.NONLINEAR_STATIC, "transient": None}))
    assert check.status == "pass" and [again(factor).status for factor in (1.026, 2.0)] == ["fail", "fail"]
    loose.update(residual=8.6e-6)
    judged = [again(factor) for factor in (1.0, 1.026, 2.0)]
    assert [item.status for item in judged] == ["pass", "warn", "fail"] and "converged too loosely" in judged[1].message


def test_a_load_that_cannot_be_checked_is_said():
    """Heated and free, with nothing to carry: the loads and reactions are round-off, measured by the force of the run, and the check says so."""
    study = ec.event_study(WARM, _sliding(), [TemperatureChange(bodies=BODY, delta=100.0)], study_type="nonlinear_static", step=1.0)
    result = ec.run(_bar((3, 2, 2)), study.model_copy(update={"transient": None}))
    check = next(c for c in result.checks if c.name == "equilibrium")
    print(f"\n{check.message}")
    assert check.status == "pass" and "too small beside the force of the run" in check.message and "would not show" in check.message
    assert check.details["reference_is"] == "the force that the run converged against" and check.details["loads_and_reactions"] < adapter.ROUND_OFF_FORCE[1] * check.details["reference"]


def test_a_run_that_stops_names_the_time():
    """A bar without hardening cannot carry more than its yield stress: the event ends there."""
    mesh = _bar()
    soft = Material(name="soft", youngs_modulus=E, poisson_ratio=0.3, density=7800.0, yield_strength=SY)
    study = ec.event_study(soft, _sliding(), [_pull(1.5 * SY, "pull")], amplitudes=[ec.amplitude("pull", *ec.UP_AND_DOWN)], step=0.1, output=0.1,
                           nonlinear={"min_increment": 1e-3})
    with pytest.raises(ConvergenceError) as info:
        ec.run(mesh, study)
    error = info.value
    reached = error.details["time_reached"]
    assert 0.8 * 4.0 < reached <= 4.0  # the load reaches the yield stress at 4 s
    assert error.details["event_fraction"] == pytest.approx(reached / T) and "last_load_factor" not in error.details
    assert f"the last converged state is at {reached:.6g} s of the 12 s of the event" in error.message and str(error) == error.message
    assert error.details["arc_length_offered"] is False
    summary = error.partial.summary
    assert summary["completed"] is False and summary["reached"] == reached and summary["reached_quantity"] == "time" and summary["target"] == T
    assert summary["restart"]["step_value"] == error.partial.steps[-1].value == reached and summary["restart"]["study_type"] == "quasi_static"


# --------------------------------------------------------------------------------------------------------- refusals
def _good(study_type="quasi_static", **options):
    options = {"amplitudes": [ec.amplitude("ramp", (0.0, 0.0), (T, 1.0))], **options}
    return ec.event_study(ELASTIC, _sliding(), [_pull(1e6, "ramp")], study_type=study_type, **options)


def _with(study, **changes):
    """Changes past the validation of the contract, as a caller can make them too."""
    for group, values in changes.items():
        study = study.model_copy(update={group: getattr(study, group).model_copy(update=values) if isinstance(values, dict) else values})
    return study


def _refusals():
    good = _good()
    ways = {"empty": ec.amplitude("ramp", (0.0, 0.0)).model_copy(update={"points": []}),
            "jump": ec.amplitude("ramp", (0.0, 0.0)).model_copy(update={"points": [(0.0, 0.0), (1.0, 0.0), (1.0, 1.0)]}),
            "early": ec.amplitude("ramp", (0.0, 0.0)).model_copy(update={"points": [(-1.0, 0.0), (1.0, 1.0)]}),
            "endless": ec.amplitude("ramp", (0.0, 0.0)).model_copy(update={"points": [(0.0, 0.0), (1.0, float("nan"))]})}
    idle = ec.amplitude("idle", (0.0, 0.0)).model_copy(update={"points": [(2.0, 0.0), (1.0, 1.0)]})
    return {
        "no duration": (_with(_good("nonlinear_static"), transient=None), NotSupportedError, "nonlinear_study_not_supported", "load history 'ramp'"),
        "no time options": (_with(good, transient=None), InputError, "no_transient", "needs 'transient' time options"),
        "duration": (_with(good, transient={"duration": 0.0}), InputError, "bad_time", "duration must be positive"),
        "output interval": (_with(good, transient={"output_interval": -1.0}), InputError, "bad_time", "output_interval must be positive"),
        "no points": (_with(good, amplitudes=[ways["empty"]]), InputError, "empty_amplitude", "has no points"),
        "jump": (_with(good, amplitudes=[ways["jump"]]), InputError, "amplitude_order", "must increase"),
        "before zero": (_with(good, amplitudes=[ways["early"]]), InputError, "amplitude_order", "starts before time zero"),
        "not a number": (_with(good, amplitudes=[ways["endless"]]), InputError, "amplitude_order", "not finite"),
        "an amplitude nothing names": (_with(good, amplitudes=[*good.amplitudes, idle]), InputError, "amplitude_order", "'idle' must increase"),
        "unknown amplitude": (_with(good, amplitudes=[]), InputError, "unknown_amplitude", "'ramp' is not defined"),
        "increments": (_with(good, nonlinear={"min_increment": 0.4}), InputError, "bad_increments", "smallest (0.4) <= first (0.25)"),
        "first increment too long": (_with(good, transient={"initial_increment": 6.0}), InputError, "bad_increments", "first (0.5) <= largest (0.25)"),
        "explicit": (_with(good, transient={"scheme": "explicit"}), NotSupportedError, "explicit_scheme_not_supported", "implicit scheme"),
        "arc length": (_with(good, nonlinear={"arc_length": True}), NotSupportedError, "arc_length_needs_proportional_load", ""),
        "arc length, older key": (_good("nonlinear_static", extra={"nl_arc_length": True}), NotSupportedError,
                                  "arc_length_needs_proportional_load", ""),
        "every second state": (_good(extra={"nl_output_every": 2}), NotSupportedError, "history_output_every", "nl_output_every"),
        "every second state of asked times": (_good("nonlinear_static", output=0.5, extra={"nl_output_every": 2}), NotSupportedError,
                                              "history_output_every", "nl_output_every"),
        "damping": (_with(good, transient={"rayleigh_alpha": -1.0}), InputError, "bad_damping", "must not be negative"),
    }


@pytest.mark.parametrize("case", sorted(_refusals()))
def test_b11_what_cannot_be_followed_is_refused_by_supported_and_by_the_run_alike(case):
    study, kind, code, words = _refusals()[case]
    mesh = _bar()
    ok, reason = _says(study, mesh)
    assert ok is False and words in reason
    with pytest.raises(FeaError) as info:
        ec.run(mesh, study)
    assert isinstance(info.value, kind) and info.value.code == code and info.value.message == reason and info.value.hint
    assert info.value.details["reasons"] == [reason]


def test_b11_several_reasons_are_all_given():
    study = _with(_good(), transient={"scheme": "explicit", "rayleigh_alpha": -1.0},
                  contacts=[Contact(kind="frictionless", faces_a=faces(2), faces_b=faces(4))])
    ok, reason = _says(study)
    assert ok is False and all(words in reason for words in ("implicit scheme", "must not be negative", "has no contact"))
    with pytest.raises(NotSupportedError) as info:
        ec.run(_bar(), study)
    assert info.value.code == "nonlinear_study_not_supported" and len(info.value.details["reasons"]) == 3
    # what this path never had stays refused in an event
    for change, words in (({"thermal": _heat()}, "heat conditions"), ({"temperature_from": "some-result"}, "temperature_from")):
        ok, reason = _says(_with(_good(), **change))
        assert ok is False and words in reason


def _heat():
    from fea.core.study import FixedTemperature

    return [FixedTemperature(faces=faces(1), temperature=300.0)]


def test_b11_two_times_of_one_stored_result_are_refused_also_with_two_histories():
    mesh = _bar()
    loads = [TemperatureFromResult(bodies=BODY, result_id="oven", time=t, amplitude=name) for t, name in ((1.0, "one"), (2.0, "two"))]
    study = ec.event_study(WARM, _sliding(), loads, amplitudes=[ec.amplitude("one", (0.0, 0.0), (T, 1.0)), ec.amplitude("two", (0.0, 1.0), (T, 0.0))])
    stored = {"oven": np.full(mesh.n_nodes, 393.15)}
    with pytest.raises(NotSupportedError) as info:
        ec.run(mesh, study, temperatures=stored)
    assert info.value.code == "temperature_times"
    # one time of it with two histories is one field with two factors: the bar grows by their sum, which is 1 all the time
    same = study.model_copy(update={"loads": [load.model_copy(update={"time": 1.0}) for load in loads]})
    result = ec.run(mesh, same, temperatures=stored)
    grown = 12e-6 * (393.15 - study.reference_temperature) * SIZE[0]
    for step in result.steps:
        assert step.node_fields["displacement"][mesh.face_nodes(2), 0] == pytest.approx(grown, rel=1e-9)


@pytest.mark.parametrize("study_type", ec.EVENT_TYPES)
def test_b14_supports_that_contradict_each_other_later_are_refused_with_the_time(study_type):
    mesh = _bar()
    supports = [Fixed(faces=faces(1)), Displacement(faces=faces(2), ux=1e-4, amplitude="early"), Displacement(faces=faces(4), ux=1e-4, amplitude="late")]
    ways = [ec.amplitude("early", (0.0, 0.0), (3.0, 1.0)), ec.amplitude("late", (0.0, 0.0), (6.0, 1.0))]
    study = ec.event_study(ELASTIC, supports, study_type=study_type, amplitudes=ways)
    # face 4 touches the fixed face 1 as well, which would contradict it for another reason: hold only the far faces
    study = study.model_copy(update={"supports": [Frictionless(faces=faces(3)), Frictionless(faces=faces(5)), *supports[1:]]})
    with pytest.raises(InputError) as info:
        ec.run(mesh, study)
    error = info.value
    assert error.code == "conflicting_constraints" and error.message.startswith("at 3 s of the event ") and error.details["time"] == 3.0
    assert error.details["nodes"] and error.hint
    together = study.model_copy(update={"supports": [s.model_copy(update={"amplitude": "early"}) if isinstance(s, Displacement) else s
                                                     for s in study.supports]})
    assert ec.run(mesh, together).summary["completed"] is True


# ----------------------------------------------------------------------------------------------- the study runner
@pytest.fixture(scope="module")
def through_the_runner():
    from fea.studies.run import run_study

    sphere = sc.Sphere(H=10e9)
    mesh = ec.octant(sphere, 3, 4)
    study = ec.sphere_study(sphere, "nonlinear_static")
    return mesh, study, sphere, run_study(mesh, study, {1: sphere.material}, backend="auto")


def test_b15_the_study_runner_sends_a_nonlinear_static_event_to_this_solver(through_the_runner):
    mesh, study, sphere, result = through_the_runner
    assert result.summary["backend"].startswith("inhouse") and result.summary["completed"] is True and result.steps[-1].value == T
    direct = ec.run(mesh, study)
    for a, b in zip(result.steps, direct.steps, strict=True):
        assert a.kind == b.kind == "time" and a.value == b.value
        assert np.abs(a.elem_fields["stress_ip"] - b.elem_fields["stress_ip"]).max() <= 1e-12 * sphere.Y
    r, _, hoop = sc.radial_and_hoop(sc.point_positions(mesh), result.steps[-1].elem_fields["stress_ip"])
    rms = float(np.sqrt(np.mean((hoop - sphere.unloaded(r)["hoop"]) ** 2))) / sphere.Y
    print(f"\nB15: hoop rms {rms:.4f} Y on the mesh (3, 4)")
    assert rms < 0.02  # measured 0.010 on this coarse mesh (section 5.5); the gates are those of test_autofrettage.py


def test_the_card_of_an_event_makes_no_statement_from_a_static_load_state():
    """A step of kind ``time`` is not taken for the full static load: the card has no peak-stress and no energy check, its error bands
    are unknown, and so it warns. The same elastic bar without a history has them (amendment 14 of the design)."""
    from fea.studies.run import run_study

    mesh = _bar((4, 2, 2))
    event = ec.event_study(ELASTIC, _sliding(), [_pull(1e6, "pull")], study_type="nonlinear_static", output=0.5,
                           amplitudes=[ec.amplitude("pull", (0.0, 0.0), (T, 1.0))])
    plain = event.model_copy(update={"loads": [_pull(1e6)], "transient": None})
    static_only = {"stress_peak", "energy_balance"}
    cards = {}
    for name, study in (("event", event), ("plain", plain)):
        card = run_study(mesh, study, {1: ELASTIC}, backend="inhouse").confidence
        cards[name] = card, {check.name: check.status for check in card.checks}
    card, checks = cards["event"]
    assert card.status == "warn" and not static_only & set(checks) and set(card.error_band.values()) == {None}
    assert checks["error_band.stress"] == checks["error_band.displacement"] == "warn"
    assert checks["nonlinear_converged"] == checks["equilibrium"] == checks["rigid_body_restraint"] == "pass"
    card, checks = cards["plain"]
    assert static_only <= set(checks) and None not in card.error_band.values()

# ---------------------------------------------------------------------------------------------------- the time axis
def test_the_names_of_the_history_are_exported():
    from fea.nonlinear import history

    assert LoadHistory is history.LoadHistory and PiecewiseLinear is history.PiecewiseLinear and turning_points is history.turning_points


def test_result_times_beside_a_corner_do_not_make_an_increment_of_their_own():
    mesh = _bar()
    third = T / 3.0
    study = ec.event_study(ELASTIC, _sliding(), [_pull(1e8, "pull")], amplitudes=[
        ec.amplitude("pull", (0.0, 0.0), (round(third, 9) + 2e-9, 1.0), (T * (1.0 - 1e-10), 0.0))], step=1.0, output=1.0 / 3.0)
    result = ec.run(mesh, study)
    assert result.summary["times"] == pytest.approx([4.0, 8.0, 12.0], abs=1e-7) and result.summary["increments"] <= 4
    assert result.steps[-1].meta["event_fraction"] == 1.0


def test_the_working_copy_ramps_what_has_no_history_and_never_takes_a_name_that_is_used():
    study = _good().model_copy(update={"loads": [_pull(1e6), _pull(1e6, "ramp over the event")],
                                       "amplitudes": [ec.amplitude("ramp over the event", (0.0, 1.0))]})
    timeline = Timeline(study)
    assert timeline.load_factors(0.25) == {"loads[0]": 0.25, "loads[1]": 1.0} and timeline.used == ["ramp over the event"]
    assert study.loads[0].amplitude is None and timeline.type == "quasi_static"
    assert timeline.time(1.0) == T and timeline.time(0.123) == pytest.approx(0.123 * T)


def test_thermal_strains_of_elements_and_of_points_are_added_in_one_shape():
    class Group:
        turning = ()

        def __init__(self, strain):
            self.dead, self.thermal_strain = np.zeros(6), strain

    ramp, back = PiecewiseLinear((0.0, 1.0), (0.0, 1.0)), PiecewiseLinear((0.0, 1.0), (1.0, 0.0))
    points = np.arange(8.0).reshape(2, 4)
    loads = EventLoads(6, {"a": ramp, "b": back}, {"a": Group(np.array([1.0, 2.0])), "b": Group(points)})
    assert np.array_equal(loads.thermal(0.25), 0.25 * np.array([[1.0], [2.0]]) + 0.75 * points)
    single = EventLoads(6, {"a": ramp}, {"a": Group(np.array([1.0, 2.0]))})
    assert single.thermal(0.5).shape == (2,) and EventLoads(6, {}, {}).thermal_strain is None


def test_an_event_with_nothing_but_its_supports_runs():
    mesh = _bar()
    study = ec.event_study(ELASTIC, [*_sliding(), Displacement(faces=faces(2), ux=1e-4, amplitude="push")],
                           amplitudes=[ec.amplitude("push", (2.0, 0.0), (6.0, 1.0), (9.0, 1.0), (T, 0.0))], step=0.5, output=0.25,
                           nonlinear=NonlinearOptions(initial_increment=0.5, max_increment=0.5).model_dump(exclude_unset=True))
    result = ec.run(mesh, study)
    ends = {step.value: float(step.node_fields["displacement"][mesh.face_nodes(2), 0].mean()) for step in result.steps}
    assert ends == pytest.approx({2.0: 0.0, 3.0: 0.25e-4, 6.0: 1e-4, 9.0: 1e-4, 12.0: 0.0}, abs=1e-16)
    assert ec.status(result)["equilibrium"] == "pass"


#: The loads of a bar of ``HARDENING`` that is at 1.2 Y at time zero and falls from there, although no single factor falls.
FALLING_TOGETHER = {
    "a constant pull and a push that ramps": ([_pull(1.2 * SY, "there"), _pull(-1.0 * SY)], [(0.0, 1.0)], ["loads[0]", "loads[1]"]),
    "a push from 0 to -1": ([_pull(1.2 * SY, "there"), _pull(1.0 * SY, "against")], [(0.0, 1.0)], ["loads[0]", "loads[1]"]),
    "a pull that grows more slowly than the push": ([_pull(SY, "there"), _pull(-1.2 * SY)], [(0.0, 1.2), (T, 1.3)], ["loads[0]", "loads[1]"]),
    "a pressure and a force": ([PressureLoad(faces=faces(2), magnitude=-1.2 * SY, amplitude="there"), _pull(-1.0 * SY)], [(0.0, 1.0)], ["loads[0]", "loads[1]"]),
}


@pytest.mark.parametrize("step", [0.1, 0.01])
@pytest.mark.parametrize("case", sorted(FALLING_TOGETHER))
def test_loads_that_fall_together_from_time_zero_are_warned_of(case, step):
    """By hand: the bar should be left with (1.2 Y - Y) / H. It sees the load at the end of the first increment and is left with less, which
    differs from one first increment to another."""
    H = (HARDENING.plastic_curve[1][0] - SY) / HARDENING.plastic_curve[1][1]
    loads, points, named = FALLING_TOGETHER[case]
    amplitudes = [ec.amplitude("there", *points), ec.amplitude("against", (0.0, 0.0), (T, -1.0))]
    result = ec.run(_bar(), ec.event_study(HARDENING, _sliding(), loads, amplitudes=amplitudes, step=step, output=0.25), controls=hc.TIGHT)
    seen = 1.2 + step * (0.1 - 1.2 if "slowly" in case else -1.0)
    peeq = result.steps[-1].elem_fields["plastic_strain_ip"]
    print(f"\n{case}, first increment {step}: {peeq.max():.4g} of {0.2 * SY / H:.4g}")
    assert np.abs(peeq - (seen - 1.0) * SY / H).max() <= 1e-10 and seen < 1.2
    check = next(c for c in result.checks if c.name == "load_at_time_zero")
    assert check.status == "warn" and sorted(check.details["factors"]) == named and check.details["first_increment_ends"] == pytest.approx(step * T)
    assert "can depend" in check.message and all(name in check.message for name in named)


def test_a_moved_face_and_a_temperature_that_fall_together_are_warned_of():
    """The end is moved by 1.5 yield strains from the start on, and heating takes strain away: neither factor falls."""
    warm = HARDENING.model_copy(update={"thermal_expansion": 12e-6})
    supports = [*_sliding(), Displacement(faces=faces(2), ux=1.5 * SY / E * SIZE[0], amplitude="there")]
    study = ec.event_study(warm, supports, [TemperatureChange(bodies=BODY, delta=0.5 * SY / E / 12e-6)], amplitudes=[ec.amplitude("there", (0.0, 1.0))],
                           step=0.1, output=0.25)
    check = next(c for c in ec.run(_bar(), study, controls=hc.TIGHT).checks if c.name == "load_at_time_zero")
    assert check.status == "warn" and sorted(check.details["factors"]) == ["loads[0]", "supports[3]"]


@pytest.mark.parametrize("case", ["below yield", "beside a ramp below yield", "constant alone", "grows in proportion", "a support that holds at zero"])
def test_what_leaves_nothing_behind_is_not_warned_of(case):
    supports, there = _sliding(), [(0.0, 1.0)]
    loads, noted = [_pull(1.2 * SY, "there")], False
    if case == "below yield":  # 0.6 Y falling to zero: no plastic strain whatever the increments
        loads, there, noted = [_pull(SY, "there")], [(0.0, 0.6), (T, 0.0)], True
    elif case == "beside a ramp below yield":
        loads, noted = [_pull(0.5 * SY, "there"), _pull(-0.4 * SY)], True
    elif case == "grows in proportion":
        loads, there = [_pull(SY, "there"), _pull(0.2 * SY, "there")], [(0.0, 0.5), (T, 1.0)]
    elif case == "a support that holds at zero":
        supports, loads, there = [*supports[1:], Displacement(faces=faces(1), ux=0.0, amplitude="there")], [_pull(1.2 * SY)], [(0.0, 1.0), (T, 0.0)]
    result = ec.run(_bar(), ec.event_study(HARDENING, supports, loads, amplitudes=[ec.amplitude("there", *there)], step=0.1, output=0.25),
                    controls=hc.TIGHT)
    assert "load_at_time_zero" not in ec.status(result)
    assert any("the first state solved is the end of the first increment" in note for note in result.provenance.notes) == noted
    if case in ("below yield", "beside a ramp below yield"):
        assert result.steps[-1].elem_fields["plastic_strain_ip"].max() == 0.0


def test_a_load_that_is_gone_after_the_first_increment_is_warned_of():
    """1.2 Y at time zero and nothing when the first increment ends: the run sees no plastic strain, so the state at time zero is solved for."""
    study = ec.event_study(HARDENING, _sliding(), [_pull(SY, "gone")], amplitudes=[ec.amplitude("gone", (0.0, 1.2), (0.1 * T, 0.0))], step=0.1, output=0.25)
    result = ec.run(_bar(), study, controls=hc.TIGHT)
    assert result.steps[-1].elem_fields["plastic_strain_ip"].max() == 0.0 and ec.status(result)["load_at_time_zero"] == "warn"
    # a load the part cannot carry at all: no equilibrium at time zero, and that is said
    soft = Material(name="soft", youngs_modulus=E, poisson_ratio=0.3, density=7800.0, yield_strength=SY)
    study = ec.event_study(soft, _sliding(), [_pull(SY, "gone")], amplitudes=[ec.amplitude("gone", (0.0, 1.2), (0.1 * T, 0.0))], step=0.1, output=0.25)
    check = next(c for c in ec.run(_bar(), study, controls=hc.TIGHT).checks if c.name == "load_at_time_zero")
    assert check.status == "warn" and "no equilibrium was found under the loads of time 0" in check.message
