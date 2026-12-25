"""The highest stress of an event, followed at every time step.

A stored step holds the stress of its own time. Between two of them the stress can rise and fall again, so the element
kernel keeps, for every element, the highest von Mises stress its integration points have had at any step. That is the
stress of the material: the Cauchy stress the results give, without the viscous and the damping parts.
"""

import math

import numpy as np
import pytest
from explicit_cases import dofs, face_traction, material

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
    assert peak["von_mises"][10] == pytest.approx(PULL * math.sin(math.pi / 4.0) ** 2, rel=5.0 * PULL_TOL)  # a quarter of the way: half the load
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


#: Displacements of a run that does not follow the peak against the run that does: the element kernel is compiled
#: without those lines, and the forces are the same (measured: equal bit for bit in both precisions).
SWITCH_TOL = {"float64": 1e-12, "float32": 1e-5}


@pytest.mark.parametrize("dtype", ["float64", "float32"])
def test_a_run_that_does_not_follow_the_peak_is_the_same_run_without_it(dtype):
    """``peak_stress`` off takes the lines out of the element kernel: the run gives no peak, and nothing else changes."""
    followed, _ = swung("neo_hookean", dtype, SWING_STEPS)
    plain, _ = swung("neo_hookean", dtype, SWING_STEPS, options={"peak_stress": False})
    assert followed.stress_peak["von_mises"][-1] > 1e8 and plain.stress_peak == {}
    moved = followed.steps[-1].node_fields["displacement"]
    assert np.abs(plain.steps[-1].node_fields["displacement"] - moved).max() <= SWITCH_TOL[dtype] * np.abs(moved).max()
    assert plain.n_steps == followed.n_steps and plain.energy["internal"][-1] == pytest.approx(followed.energy["internal"][-1], rel=SWITCH_TOL[dtype])


# ------------------------------------------------------------------------------------------ the study
#: Points of a load history in a study, which is linear between them: enough that its corners start no vibration to speak of.
HISTORY_POINTS = 41
#: The stresses of the two studies against the traction of their load history (measured: 9e-4 at the top of the rise and
#: fall, 2.1e-3 at a third of it, where the bar still follows the load a little late; 2.5e-5 at the end of the rise).
STUDY_TOL = 5e-3


def event(history, **extra) -> StudySpec:
    """The bar pulled by a force that follows ``history`` (of the share of the event that has passed), with four stored steps."""
    span = PULL_TRANSITS * LENGTH / math.sqrt(E / RHO)
    faces = lambda *ids: FacesById(ids=list(ids))  # noqa: E731
    shares = np.linspace(0.0, 1.0, HISTORY_POINTS)
    return StudySpec(
        name="pulled and let go", type="dynamic", materials=[MaterialAssignment(bodies=BodiesById(ids=[1]), material="bar")],
        supports=[Fixed(faces=faces(X0))], loads=[ForceLoad(faces=faces(X1), vector=(PULL * SIDE**2, 0.0, 0.0), amplitude="history")],
        amplitudes=[Amplitude(name="history", points=[(float(share * span), float(history(share))) for share in shares])],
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
    (text,) = [a.text for a in result.assumptions if "max_von_mises_over_time" in a.text]
    missed = s["max_von_mises_all_steps"] / s["max_von_mises_points_stored"] - 1.0
    assert missed == pytest.approx(PULL / at_a_third - 1.0, rel=0.02) and missed > 30.0 * PEAK_MISSED  # a third above
    assert f"the largest of the 4 stored times, the start included, and not of all {s['time_steps']} time steps" in text
    assert f"(max_von_mises_all_steps): its highest von Mises value was {s['max_von_mises_all_steps']:.4g} Pa" in text
    assert f"reached by t = {s['max_von_mises_all_steps_time']:.4g} s" in text
    assert f"That is {100.0 * missed:.1f} % above the highest of the same points at the stored times ({s['max_von_mises_points_stored']:.4g} Pa)" in text
    assert "a peak between two stored times is missed" in text and "transient.output_interval" in text


def test_a_study_whose_stress_is_highest_at_a_stored_time_says_that_nothing_was_missed():
    """The load rises to the end, where the last stored step is."""
    mesh = box_mesh((LENGTH, SIDE, SIDE), (8, 1, 1))
    result = run_explicit_study(mesh, event(lambda share: math.sin(0.5 * math.pi * share) ** 2), {1: BAR})
    s = result.summary
    assert s["max_von_mises_all_steps"] == pytest.approx(PULL, rel=STUDY_TOL)
    assert s["max_von_mises_points_stored"] == pytest.approx(PULL, rel=STUDY_TOL)
    assert 0.0 <= s["max_von_mises_all_steps"] / s["max_von_mises_points_stored"] - 1.0 < 0.1 * PEAK_MISSED
    (text,) = [a.text for a in result.assumptions if "max_von_mises_over_time" in a.text]
    assert f"The stored times hold it to within {100.0 * PEAK_MISSED:g} %: no peak between two stored times is missed." in text
    assert "a peak between two stored times is missed" not in text and "transient.output_interval" not in text


def test_a_study_that_does_not_follow_the_peak_says_so_and_gives_no_number():
    """With ``explicit_peak_stress`` off the summary holds no peak of all time steps, and the result says what that leaves out."""
    mesh = box_mesh((LENGTH, SIDE, SIDE), (8, 1, 1))
    rise_and_fall = lambda share: math.sin(math.pi * share) ** 2  # noqa: E731
    result = run_explicit_study(mesh, event(rise_and_fall, explicit_peak_stress=False), {1: BAR})
    s = result.summary
    shares = np.linspace(0.0, 1.0, HISTORY_POINTS)
    at_a_third = PULL * np.interp(1.0 / 3.0, shares, [rise_and_fall(share) for share in shares])
    for key in ("max_von_mises_all_steps", "max_von_mises_all_steps_time", "max_von_mises_all_steps_element", "max_von_mises_points_stored"):
        assert key in s and s[key] is None, key
    assert s["max_von_mises_over_time"] == pytest.approx(at_a_third, rel=STUDY_TOL)  # the stored steps, as with it on
    (text,) = [a.text for a in result.assumptions if "max_von_mises_over_time" in a.text]
    assert f"not of all {s['time_steps']} time steps: a peak between two stored times is missed" in text and "transient.output_interval" in text
    assert "The stress was not followed at every time step, because solver.extra explicit_peak_stress is off." in text
    assert "max_von_mises_all_steps" not in text
    assert "max_von_mises_all_steps" not in run_numbers(s) and "max_von_mises_over_time" in run_numbers(s)
