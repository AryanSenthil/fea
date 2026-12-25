"""The highest stress of an event, followed at every time step.

A stored step holds the stress of its own time. Between two of them the stress can rise and fall again, so the element
kernel keeps, for every element, the highest von Mises stress its integration points have had at any step. That is the
stress of the material: the Cauchy stress the results give, without the viscous and the damping parts.
"""

import math

import numpy as np
import pytest
from explicit_cases import dofs, face_traction, material
from impact_cases import join

from fea.core.errors import JobCancelled, SolverError
from fea.core.geometry import BodiesById, FacesById
from fea.core.study import (
    Amplitude,
    Fixed,
    ForceLoad,
    MaterialAssignment,
    NonlinearOptions,
    SolverOptions,
    StudySpec,
    TransientOptions,
)
from fea.core.testing import BOX_FACES, box_mesh
from fea.explicit import ExplicitOptions, NodalLoad, ThermalStrain, run_explicit, run_explicit_study
from fea.explicit.solver import _Run
from fea.explicit.study import PEAK_MISSED
from fea.results.derive import von_mises
from fea.results.query import run_numbers

pytestmark = pytest.mark.gpu

E, RHO = 200e9, 7800.0
STEEL = material(E=E, nu=0.3, rho=RHO, yield_strength=250e6)
#: A bar whose axial motion is one-dimensional: no lateral strain.
BAR = material(name="bar", E=E, nu=0.0, rho=RHO)
NO_VISCOSITY = {"bulk_viscosity_linear": 0.0, "bulk_viscosity_quadratic": 0.0}
X0, X1 = BOX_FACES["x0"], BOX_FACES["x1"]
#: The kernel's peak of every element against the largest von Mises stress of its integration points over all stored
#: steps of the same run, with every step stored (measured: 4e-16 in double precision, 2e-7 in single).
SAME_RUN_TOL = {"float64": 1e-12, "float32": 2e-6}
#: The peaks of a run that stores two steps against those of the run that stores all of them, with the same fixed step
#: (measured: 2e-13 in double precision, 1e-5 in single, where the two runs round the step differently).
OTHER_RUN_TOL = {"float64": 1e-10, "float32": 1e-4}
#: A swing fast enough to yield the plastic model and to strain the hyperelastic ones by a percent; the linear model
#: is swung gently.
SWING_SPEED = {"linear": 5.0, "neo_hookean": 60.0, "svk": 60.0, "j2": 60.0}
SWING_STEPS = 360  # past the first turn of the swing: the stress is highest at step 330 of the elastic models
#: The slow pull: the load rises and falls over this many passes of a wave along the bar.
PULL_TRANSITS = 100
LENGTH, SIDE, PULL = 0.1, 0.0125, 4.0e7  # m, m, Pa
#: The highest stress of the slow pull against the traction at its top (measured: 2.6e-4, what is left of the motion).
PULL_TOL = 1e-3


def cantilever():
    mesh = box_mesh((0.04, 0.01, 0.01), (6, 2, 2))
    return mesh, dofs(mesh.face_nodes(X0))


def swing(mesh, speed):
    """Start velocities of a cantilever set swinging: the free end moves fastest, sideways and along."""
    s = mesh.nodes[:, 0] / 0.04
    velocity = np.zeros((mesh.n_nodes, 3))
    velocity[:, 1] = speed * s * s
    velocity[:, 0] = 0.3 * speed * s
    velocity[mesh.face_nodes(X0)] = 0.0
    return velocity


def points(step):
    """Von Mises stress at the integration points of a stored step, (n_elements, 4)."""
    return von_mises(step.elem_fields["stress_ip"])


def swung(model, dtype, stored_every, **more):
    """The cantilever over ``SWING_STEPS`` equal steps, storing a step every ``stored_every`` of them."""
    mesh, held = cantilever()
    options = {"material_model": model, "store_ip_fields": True} | more.pop("options", {})
    start = dict(fixed_dofs=held, initial_velocity=swing(mesh, SWING_SPEED[model]), dtype=dtype, **more)
    bound = run_explicit(mesh, {1: STEEL}, duration=1e-9, output_interval=1e-9, options=ExplicitOptions(**options), **start).stable_dt_estimate
    dt = 0.9 * bound
    result = run_explicit(mesh, {1: STEEL}, duration=SWING_STEPS * dt, output_interval=stored_every * dt,
                          options=ExplicitOptions(dt_fixed=dt, **options), **start)
    assert result.n_steps == SWING_STEPS and len(result.steps) == SWING_STEPS // stored_every + 1
    return result, dt


@pytest.mark.parametrize("dtype", ["float64", "float32"])
@pytest.mark.parametrize("model", ["linear", "neo_hookean", "svk", "j2"])
def test_the_peak_of_every_element_is_the_largest_of_all_its_steps(model, dtype):
    """With every step stored, the peak of each element is recomputed on the host from the stored stresses. A second run
    with the same steps stores the start and the end only, and holds the same peaks."""
    every, dt = swung(model, dtype, 1)
    few, _ = swung(model, dtype, SWING_STEPS)
    history = np.array([points(step).max(axis=1) for step in every.steps])  # steps, elements
    host = history.max(axis=0)
    peak = every.stress_peak
    assert peak["by_element"] == pytest.approx(host, rel=SAME_RUN_TOL[dtype])
    assert peak["von_mises"][-1] == pytest.approx(host.max(), rel=SAME_RUN_TOL[dtype])
    assert peak["element"] == host.argmax()
    # the history is the highest so far at every record, which here is every step
    assert peak["von_mises"] == pytest.approx(np.maximum.accumulate(history.max(axis=1)), rel=SAME_RUN_TOL[dtype])
    assert peak["time"] == pytest.approx(dt * np.arange(SWING_STEPS + 1), rel=1e-9)
    assert peak["stored"] == pytest.approx(host.max(), rel=SAME_RUN_TOL[dtype])  # every step is a stored one

    seen = few.stress_peak
    assert seen["by_element"] == pytest.approx(peak["by_element"], rel=OTHER_RUN_TOL[dtype])
    assert seen["von_mises"][-1] == pytest.approx(host.max(), rel=OTHER_RUN_TOL[dtype]) and seen["element"] == peak["element"]
    assert len(seen["time"]) == 2 and seen["von_mises"][0] == 0.0  # the start, at rest in shape, and the end
    # what its two stored steps hold is less: the stress was highest in between
    ends = max(points(step).max() for step in few.steps)
    assert seen["stored"] == pytest.approx(ends, rel=SAME_RUN_TOL[dtype])
    assert ends == pytest.approx(history[-1].max(), rel=OTHER_RUN_TOL[dtype])
    if model == "j2":  # the bar yields, and the stress stays on the yield limit: the end holds nearly all of it
        assert max(float(step.node_fields["plastic_strain"].max()) for step in every.steps) > 0.01
        assert 0.999 < seen["stored"] / seen["von_mises"][-1] <= 1.0 + SAME_RUN_TOL[dtype]
    else:  # measured: the end holds 0.79 of the highest
        assert seen["stored"] < 0.85 * seen["von_mises"][-1]
        assert 0.8 * SWING_STEPS < history.max(axis=1).argmax() < SWING_STEPS


@pytest.mark.parametrize("dtype", ["float64", "float32"])
@pytest.mark.parametrize("model", ["linear", "neo_hookean", "j2"])
def test_thermal_strain_and_stiffness_damping_leave_the_peak_that_of_the_material(model, dtype):
    """The stress of an expansion is taken off before the peak is read, and the damping stress never joins it: the peak is
    that of the stresses the stored steps give."""
    mesh, _ = cantilever()
    heat = ThermalStrain(3.0e-4 * (1.0 + mesh.nodes[mesh.tets[:, :4]].mean(axis=1)[:, 0] / 0.04), amplitude=lambda t: min(t / 2.0e-5, 1.0))
    every, _ = swung(model, dtype, 1, thermal=heat, options={"stiffness_damping": 2.0e-8})
    host = np.max([points(step).max(axis=1) for step in every.steps], axis=0)
    assert every.energy["damping"][-1] > 0.0 and np.abs(every.energy["thermal"]).max() > 0.0
    assert every.stress_peak["by_element"] == pytest.approx(host, rel=SAME_RUN_TOL[dtype])
    assert every.stress_peak["element"] == host.argmax()


@pytest.mark.parametrize("dtype", ["float64", "float32"])
def test_a_slow_pull_that_is_let_go_peaks_between_the_stored_times(dtype):
    """A bar held at one end is pulled at the other by a traction that rises to ``PULL`` and falls back to nothing, slowly
    against the passes of a wave. In the middle of the event the whole bar is at that stress; the two stored steps, the
    start and the end, hold none of it."""
    mesh = box_mesh((LENGTH, SIDE, SIDE), (8, 1, 1))
    span = PULL_TRANSITS * LENGTH / math.sqrt(E / RHO)
    result = run_explicit(
        mesh, {1: BAR}, duration=span, fixed_dofs=dofs(np.flatnonzero(mesh.nodes[:, 0] < 1e-12)), output_interval=span, dtype=dtype,
        f_ext=NodalLoad(pattern=face_traction(mesh, X1, (PULL, 0.0, 0.0)), amplitude=lambda t: math.sin(math.pi * t / span) ** 2),
        options=ExplicitOptions(energy_interval=span / 40, **NO_VISCOSITY))
    peak = result.stress_peak
    assert len(result.steps) == 2 and len(peak["time"]) == 41
    assert peak["von_mises"][-1] == pytest.approx(PULL, rel=PULL_TOL)
    assert peak["by_element"] == pytest.approx(np.full(mesh.n_tets, PULL), rel=PULL_TOL)  # every element was there
    # the record in the middle of the event is the first to hold it, and the history never falls
    first = int(np.argmax(peak["von_mises"] >= peak["von_mises"][-1]))
    assert peak["time"][first] == pytest.approx(span / 2.0, rel=1e-9) and np.all(np.diff(peak["von_mises"]) >= 0.0)
    # a quarter of the way: half the load (measured: 3.1e-4 off in both precisions)
    assert peak["von_mises"][10] == pytest.approx(PULL * math.sin(math.pi / 4.0) ** 2, rel=PULL_TOL)
    # every element's own highest at the two stored times, which the result keeps beside its highest of all steps
    assert peak["stored_by_element"].shape == (mesh.n_tets,) and peak["stored_by_element"].max() == peak["stored"]
    # the stored steps: at the integration points and at the nodes (measured: 1.1e-4 and 1.3e-4 of the pull)
    assert peak["stored"] < PULL_TOL * PULL
    assert max(von_mises(step.node_fields["stress"]).max() for step in result.steps) < PULL_TOL * PULL
    assert result.energy["balance_error"].max() < 1e-3


@pytest.mark.parametrize("dtype", ["float64", "float32"])
def test_a_repeated_chunk_gives_back_the_peak_it_had(dtype):
    """A chunk of steps whose stable step shrank is thrown away and taken again. The peak of the steps thrown away goes with them."""
    mesh, held = cantilever()
    run = _Run(mesh, {1: STEEL}, None, held, None, swing(mesh, SWING_SPEED["linear"]), None, dtype, ExplicitOptions())
    bound = run.initial_forces()
    assert run.stress_peak() == 0.0  # at rest in shape
    run.advance(0.0, 0.5 * bound, 10, bound)
    kept = run.vm_peak.numpy().copy()
    run.save()
    run.advance(10 * 0.5 * bound, 0.5 * bound, 30, bound)
    later = run.vm_peak.numpy().copy()
    # measured: 28 MPa after 10 steps, 54 MPa after 40
    assert kept.max() > 1e7 and np.all(later >= kept) and later.max() > 1.5 * kept.max() and run.stress_peak() == later.max()
    run.restore()
    assert np.array_equal(run.vm_peak.numpy(), kept) and run.stress_peak() == kept.max()


def stop_after(polls):
    """A cancel function that says stop at its ``polls + 1``-th call (the engine asks once before every chunk of steps)."""
    asked = {"n": 0}

    def cancel():
        asked["n"] += 1
        return asked["n"] > polls
    return cancel


@pytest.mark.parametrize("dtype", ["float64", "float32"])
@pytest.mark.parametrize("model", ["linear", "neo_hookean", "svk", "j2"])
def test_a_run_that_does_not_follow_the_peak_is_the_same_run_without_it(model, dtype):
    """``peak_stress`` off takes the lines out of the element kernel: the run gives no peak, and nothing else changes.
    The lines only read what the forces are made of, so the two runs are the same number for number: every field of
    every stored step and every energy record (measured: equal bit for bit, four models, both precisions)."""
    followed, _ = swung(model, dtype, SWING_STEPS // 6)
    plain, _ = swung(model, dtype, SWING_STEPS // 6, options={"peak_stress": False})
    assert followed.stress_peak["von_mises"][-1] > 1e7 and plain.stress_peak == {}
    assert plain.n_steps == followed.n_steps and len(plain.steps) == len(followed.steps) == 7
    for one, other in zip(plain.steps, followed.steps, strict=True):
        assert set(one.node_fields) == set(other.node_fields) and set(one.elem_fields) == set(other.elem_fields)
        for name, values in (one.node_fields | one.elem_fields).items():
            assert np.array_equal(values, (other.node_fields | other.elem_fields)[name]), name
    assert set(plain.energy) == set(followed.energy)
    for key, values in plain.energy.items():
        assert np.array_equal(values, followed.energy[key]), key


@pytest.mark.parametrize("dtype", ["float64", "float32"])
def test_a_run_stopped_between_two_records_gives_the_peak_of_its_last_record(dtype):
    """A cancelled run has taken steps after its last energy record. The peak it hands back is one thing: the history, the
    value of every element and the element named all end at that record, and ``time`` says how far that is."""
    mesh, held = cantilever()
    start = dict(fixed_dofs=held, initial_velocity=swing(mesh, SWING_SPEED["linear"]), dtype=dtype)
    bound = run_explicit(mesh, {1: STEEL}, duration=1e-9, output_interval=1e-9, options=ExplicitOptions(), **start).stable_dt_estimate
    dt = 0.9 * bound
    with pytest.raises(JobCancelled) as stopped:
        run_explicit(mesh, {1: STEEL}, duration=SWING_STEPS * dt, output_interval=SWING_STEPS * dt, cancel=stop_after(2),
                     options=ExplicitOptions(dt_fixed=dt, energy_interval=SWING_STEPS // 2 * dt), **start)
    partial = stopped.value.partial
    peak = partial.stress_peak
    # two chunks of steps were taken (measured: 128 steps) and no record after the start, where the bar is at rest in shape
    assert 0 < partial.n_steps < SWING_STEPS // 2 and partial.time_reached > 0.0 and len(partial.steps) == 1
    assert list(peak["time"]) == [0.0] and list(peak["von_mises"]) == [0.0]
    assert peak["by_element"].max() == 0.0 and peak["stored"] == 0.0 and not peak["stored_by_element"].any()

    # stopped later, with a record behind it: the peak is that of the record, and the steps after it are left out
    with pytest.raises(JobCancelled) as stopped:
        run_explicit(mesh, {1: STEEL}, duration=SWING_STEPS * dt, output_interval=SWING_STEPS * dt, cancel=stop_after(6),
                     options=ExplicitOptions(dt_fixed=dt, energy_interval=50 * dt), **start)
    partial = stopped.value.partial
    peak = partial.stress_peak
    assert len(peak["time"]) >= 2 and peak["time"][-1] == pytest.approx(50 * (len(peak["time"]) - 1) * dt, rel=1e-9)
    assert peak["time"][-1] <= partial.time_reached and len(peak["time"]) == len(partial.energy["time"])
    assert peak["von_mises"][-1] > 1e7  # measured: 5.4e7 Pa at the record of step 50
    assert peak["von_mises"][-1] == peak["by_element"].max() == peak["by_element"][peak["element"]]


@pytest.mark.parametrize("limit", [0.05, None])
def test_a_run_stopped_as_unstable_gives_no_stress_of_the_blow_up(limit):
    """With a step above the stable one the run is stopped, by its energy balance or, without that check, when a value
    is no longer finite. The stress of the record that stopped it is not a stress of the part: the peak ends at the
    last record that passed its checks."""
    mesh, held = cantilever()
    start = dict(fixed_dofs=held, initial_velocity=swing(mesh, SWING_SPEED["linear"]), dtype="float64")
    bound = run_explicit(mesh, {1: STEEL}, duration=1e-9, output_interval=1e-9, options=ExplicitOptions(), **start).stable_dt_estimate
    dt = 1.3 * bound
    with pytest.raises(SolverError) as stopped:
        run_explicit(mesh, {1: STEEL}, duration=400 * dt, output_interval=400 * dt,
                     options=ExplicitOptions(dt_fixed=dt, energy_interval=10 * dt, energy_balance_limit=limit), **start)
    assert stopped.value.code == ("energy_balance" if limit is not None else "diverged")
    peak = stopped.value.partial.stress_peak
    by_element = peak["by_element"]
    assert np.isfinite(by_element).all() and np.isfinite(peak["von_mises"]).all() and len(peak["time"]) >= 2
    assert peak["von_mises"][-1] == by_element.max() == by_element[peak["element"]]
    records = len(stopped.value.partial.energy["time"])
    if limit is not None:
        # the record of step 20 holds 8.3e17 Pa and breaks the energy balance: it is in the energies and not in the peak.
        # The one before it passed (measured: 6.2e8 Pa, already on the way up)
        assert records == 3 and len(peak["time"]) == 2 and 1e8 < peak["von_mises"][-1] < 1e9
    else:
        # with the energy check switched off, a record whose values are finite passes whatever their size: the same record of
        # step 20 is now the last that passed, and the run stops inside the next steps, where the values are no longer finite
        assert records == 3 and len(peak["time"]) == 3 and peak["von_mises"][-1] > 1e15


# ------------------------------------------------------------------------------------------ the study
#: Points of a load history in a study, which is linear between them: enough that its corners start no vibration to speak of.
HISTORY_POINTS = 41
#: The stresses of the two studies against the traction of their load history (measured: 9e-4 at the top of the rise and
#: fall, 2.1e-3 at a third of it, where the bar still follows the load a little late; 2.5e-5 at the end of the rise).
STUDY_TOL = 5e-3


def event(*histories, **extra) -> StudySpec:
    """The bar pulled by a force that follows ``history`` (of the share of the event that has passed), with four stored
    steps. With more than one history: as many bars side by side, bar k with the faces of ``join`` and its own history."""
    span = PULL_TRANSITS * LENGTH / math.sqrt(E / RHO)
    faces = lambda *ids: FacesById(ids=list(ids))  # noqa: E731
    shares = np.linspace(0.0, 1.0, HISTORY_POINTS)
    bars = range(len(histories))
    return StudySpec(
        name="pulled and let go", type="dynamic",
        materials=[MaterialAssignment(bodies=BodiesById(ids=[k + 1 for k in bars]), material="bar")],
        supports=[Fixed(faces=faces(*(X0 + 6 * k for k in bars)))],
        loads=[ForceLoad(faces=faces(X1 + 6 * k), vector=(PULL * SIDE**2, 0.0, 0.0), amplitude=f"history {k}") for k in bars],
        amplitudes=[Amplitude(name=f"history {k}", points=[(float(share * span), float(history(share))) for share in shares])
                    for k, history in enumerate(histories)],
        transient=TransientOptions(scheme="explicit", duration=span, output_interval=span / 3.0),
        nonlinear=NonlinearOptions(large_deformation=False), solver=SolverOptions(precision="double", extra=extra))


def test_a_study_gives_the_peak_of_all_steps_and_says_what_the_stored_times_missed():
    """The load of the event rises to its top at half time and falls back. The four stored steps catch three quarters of
    the top; the summary also holds the highest stress of all time steps, and the result says how far apart the two are."""
    mesh = box_mesh((LENGTH, SIDE, SIDE), (8, 1, 1))
    rise_and_fall = lambda share: math.sin(math.pi * share) ** 2  # noqa: E731
    result = run_explicit_study(mesh, event(rise_and_fall), {1: BAR})
    s = result.summary
    span = PULL_TRANSITS * LENGTH / math.sqrt(E / RHO)
    shares = np.linspace(0.0, 1.0, HISTORY_POINTS)
    at_a_third = PULL * np.interp(1.0 / 3.0, shares, [rise_and_fall(share) for share in shares])  # 0.749 of the top
    assert len(result.steps) == 4 and s["time_steps"] > 1000
    assert s["max_von_mises_all_steps"] == pytest.approx(PULL, rel=STUDY_TOL)
    assert s["max_von_mises_points_stored"] == pytest.approx(at_a_third, rel=STUDY_TOL)
    assert s["max_von_mises_over_time"] == pytest.approx(at_a_third, rel=STUDY_TOL)  # the nodal stress of the stored steps, as before
    assert s["max_von_mises_all_steps_time"] == pytest.approx(span / 2.0, rel=0.02)  # the energy record that first holds it
    assert 0 <= s["max_von_mises_all_steps_element"] < mesh.n_tets
    assert s["max_von_mises_all_steps_until"] == pytest.approx(span, rel=1e-9) == s["time_reached"]  # followed to the end
    # of every element's own peak the stored times show three quarters: a quarter of the top is missed
    assert s["max_von_mises_missed"] == pytest.approx(PULL - at_a_third, rel=4.0 * STUDY_TOL) and 0 <= s["max_von_mises_missed_element"] < mesh.n_tets
    # the summary of the results reads the same numbers under their own names
    assert run_numbers(s)["max_von_mises_all_steps"] == {
        "value": s["max_von_mises_all_steps"], "unit": "Pa", "time": s["max_von_mises_all_steps_time"],
        "until": s["max_von_mises_all_steps_until"], "element": s["max_von_mises_all_steps_element"],
        "at_stored_times": s["max_von_mises_points_stored"], "missed_most": s["max_von_mises_missed"],
        "missed_most_element": s["max_von_mises_missed_element"], "time_steps": s["time_steps"]}
    (text,) = [a.text for a in result.assumptions if "max_von_mises_over_time" in a.text]
    missed = s["max_von_mises_all_steps"] / s["max_von_mises_points_stored"] - 1.0
    assert missed == pytest.approx(PULL / at_a_third - 1.0, rel=0.02) and missed > 30.0 * PEAK_MISSED  # a third above
    assert f"the largest of the 4 stored times, the start included, and not of all {s['time_steps']} time steps" in text
    assert f"(max_von_mises_all_steps): its highest von Mises value was {s['max_von_mises_all_steps']:.4g} Pa" in text
    assert f"reached by t = {s['max_von_mises_all_steps_time']:.4g} s" in text
    assert f"That is {100.0 * missed:.1f} % above the highest of the same points at the stored times ({s['max_von_mises_points_stored']:.4g} Pa)" in text
    assert "a peak between two stored times is missed" in text and "transient.output_interval" in text
    assert text.startswith("The highest stress over the event at the nodes (max_von_mises_over_time) is the largest of")
    assert text.endswith("so it can be above them: the two numbers are not to be compared with each other.")
    assert "up to t =" not in text and "The stored times hold none of it" not in text  # the run reached its end


def test_a_study_whose_stress_is_highest_at_a_stored_time_says_that_nothing_was_missed():
    """The load rises to the end, where the last stored step is."""
    mesh = box_mesh((LENGTH, SIDE, SIDE), (8, 1, 1))
    result = run_explicit_study(mesh, event(lambda share: math.sin(0.5 * math.pi * share) ** 2), {1: BAR})
    s = result.summary
    assert s["max_von_mises_all_steps"] == pytest.approx(PULL, rel=STUDY_TOL)
    assert s["max_von_mises_points_stored"] == pytest.approx(PULL, rel=STUDY_TOL)
    # the two come from two formulas for the same stress (measured: the same number here; they can differ by rounding,
    # 2e-16 of the value in double precision)
    assert -SAME_RUN_TOL["float64"] <= s["max_von_mises_all_steps"] / s["max_von_mises_points_stored"] - 1.0 < 0.1 * PEAK_MISSED
    assert 0.0 <= s["max_von_mises_missed"] < 0.1 * PEAK_MISSED * PULL  # and no element had more between two stored times
    (text,) = [a.text for a in result.assumptions if "max_von_mises_over_time" in a.text]
    within = f"{100.0 * PEAK_MISSED:g} %"
    assert (f"The stored times hold it to within {within}, and the peak of every element to within {within} of it: no peak between two stored "
            "times is missed.") in text
    assert "a peak between two stored times is missed" not in text and "transient.output_interval" not in text


def test_a_peak_that_one_part_had_between_two_stored_times_is_not_hidden_by_another_part():
    """Two bars side by side. The first is pulled and let go, with its top between two stored times; the second is pulled
    to nearly the same stress and held to the end, which is a stored time. The highest stress of the model is then on
    record to within the limit, and the peak of the first bar is still missed: the result says so and names an element of it."""
    bar = box_mesh((LENGTH, SIDE, SIDE), (8, 1, 1))
    mesh = join([bar, box_mesh((LENGTH, SIDE, SIDE), (8, 1, 1), origin=(0.0, 3.0 * SIDE, 0.0))])
    rise_and_fall = lambda share: math.sin(math.pi * share) ** 2  # noqa: E731
    held = 0.993  # of the pull: below the top of the first bar by less than PEAK_MISSED
    result = run_explicit_study(mesh, event(rise_and_fall, lambda share: held * math.sin(0.5 * math.pi * share) ** 2), {1: BAR, 2: BAR})
    s = result.summary
    shares = np.linspace(0.0, 1.0, HISTORY_POINTS)
    at_a_third = PULL * np.interp(1.0 / 3.0, shares, [rise_and_fall(share) for share in shares])
    assert s["max_von_mises_all_steps"] == pytest.approx(PULL, rel=STUDY_TOL) and s["max_von_mises_all_steps_element"] < bar.n_tets
    assert s["max_von_mises_points_stored"] == pytest.approx(held * PULL, rel=STUDY_TOL)
    assert 0.0 < s["max_von_mises_all_steps"] / s["max_von_mises_points_stored"] - 1.0 < PEAK_MISSED  # measured: 0.7 %
    assert s["max_von_mises_missed_element"] < bar.n_tets  # an element of the first bar
    assert s["max_von_mises_missed"] == pytest.approx(PULL - at_a_third, rel=4.0 * STUDY_TOL)  # a quarter of the top
    (text,) = [a.text for a in result.assumptions if "max_von_mises_over_time" in a.text]
    assert (f"The stored times hold that value to within {100.0 * PEAK_MISSED:g} %, but not the peak of every element: element "
            f"{s['max_von_mises_missed_element']} reached ") in text
    assert "A peak between two stored times is missed there. A smaller transient.output_interval stores more of them." in text
    assert "no peak between two stored times is missed" not in text


def test_a_study_stopped_before_its_second_stored_time_does_not_say_that_nothing_was_missed():
    """A cancelled run whose only stored step is the start, at rest: the stored times hold none of the stress the run
    had, and the result says up to which time the stress was followed."""
    mesh = box_mesh((LENGTH, SIDE, SIDE), (8, 1, 1))
    rise_and_fall = lambda share: math.sin(math.pi * share) ** 2  # noqa: E731
    with pytest.raises(JobCancelled) as stopped:
        run_explicit_study(mesh, event(rise_and_fall), {1: BAR}, cancel=stop_after(30))
    partial = stopped.value.partial
    s = partial.summary
    # measured: 609 time steps, the stress followed up to 7.8e6 Pa
    assert len(partial.steps) == 1 and not s["completed"] and s["time_steps"] > 100
    assert s["max_von_mises_points_stored"] == 0.0 and s["max_von_mises_all_steps"] > 1e6
    assert s["max_von_mises_missed"] == s["max_von_mises_all_steps"]  # of an element's peak the stored times show nothing
    assert 0.0 < s["max_von_mises_all_steps_until"] <= s["time_reached"]
    (text,) = [a.text for a in partial.assumptions if "max_von_mises_over_time" in a.text]
    assert "The stored times hold none of it: the same points are at 0 Pa there." in text
    assert "no peak between two stored times is missed" not in text and "to within" not in text
    cut_short = s["max_von_mises_all_steps_until"] < s["time_reached"]
    assert (f"up to t = {s['max_von_mises_all_steps_until']:.4g} s, the last energy record before the run stopped at t = "
            f"{s['time_reached']:.4g} s," in text) == cut_short
    assert ("The time steps after that record are not in these numbers." in text) == cut_short

    # stopped before its first energy record after the start: nothing of the steps taken is in the numbers, and it says so
    with pytest.raises(JobCancelled) as stopped:
        span = PULL_TRANSITS * LENGTH / math.sqrt(E / RHO)
        run_explicit_study(mesh, event(rise_and_fall, explicit_energy_interval=span / 4.0), {1: BAR}, cancel=stop_after(4))
    s = stopped.value.partial.summary
    (text,) = [a.text for a in stopped.value.partial.assumptions if "max_von_mises_over_time" in a.text]
    assert s["time_steps"] > 50 and s["time_reached"] > 0.0  # measured: 192 time steps
    assert s["max_von_mises_all_steps"] == 0.0 and s["max_von_mises_all_steps_until"] == 0.0
    assert f"up to t = 0 s, the last energy record before the run stopped at t = {s['time_reached']:.4g} s," in text
    assert "The time steps after that record are not in these numbers." in text


def test_a_study_that_does_not_follow_the_peak_says_so_and_gives_no_number():
    """With ``explicit_peak_stress`` off the summary holds no peak of all time steps, and the result says what that leaves out."""
    mesh = box_mesh((LENGTH, SIDE, SIDE), (8, 1, 1))
    rise_and_fall = lambda share: math.sin(math.pi * share) ** 2  # noqa: E731
    result = run_explicit_study(mesh, event(rise_and_fall, explicit_peak_stress=False), {1: BAR})
    s = result.summary
    shares = np.linspace(0.0, 1.0, HISTORY_POINTS)
    at_a_third = PULL * np.interp(1.0 / 3.0, shares, [rise_and_fall(share) for share in shares])
    for key in ("max_von_mises_all_steps", "max_von_mises_all_steps_time", "max_von_mises_all_steps_until", "max_von_mises_all_steps_element",
                "max_von_mises_points_stored", "max_von_mises_missed", "max_von_mises_missed_element"):
        assert key in s and s[key] is None, key
    assert s["max_von_mises_over_time"] == pytest.approx(at_a_third, rel=STUDY_TOL)  # the stored steps, as with it on
    (text,) = [a.text for a in result.assumptions if "max_von_mises_over_time" in a.text]
    assert f"not of all {s['time_steps']} time steps: a peak between two stored times is missed" in text and "transient.output_interval" in text
    assert "The stress was not followed at every time step, because solver.extra explicit_peak_stress is off." in text
    assert "max_von_mises_all_steps" not in text
    assert "max_von_mises_all_steps" not in run_numbers(s) and "max_von_mises_over_time" in run_numbers(s)
