"""Event studies through ``run_ccx_study``: how many results a study asks for, and runs CalculiX stops part-way.

The size limits for printed output (``NODE_PRINT_NODE_LIMIT``, ``IP_STRESS_ELEMENT_LIMIT``) are judged on the
number of results the study asks for (``fea.ccx.steps_nonlinear.planned_outputs``), so that number is compared
here with what CalculiX wrote for every kind of event. The stop rule (CalculiX ends a run before the end of
the study: the converged results come back with a failed ``ccx_run`` check) is measured on a quasi-static and
on an implicit dynamic event. Helpers come from ``test_solve_linear``; 4 threads.
"""

from __future__ import annotations

import numpy as np
import pytest
from test_solve_contract import assert_contract
from test_solve_linear import SLIDE, STEEL, THREADS, check, faces, run_dir, solve, study

import fea.ccx.solve as solve_module
from fea.ccx import run_ccx_study
from fea.ccx.steps_nonlinear import planned_outputs
from fea.core.errors import NotSupportedError
from fea.core.materials import Material
from fea.core.study import Amplitude, Fixed, FixedTemperature, ForceLoad, PressureLoad, StudySpec
from fea.core.testing import box_mesh

pytestmark = pytest.mark.ccx

ROD = dict(size=(0.1, 0.01, 0.01), divisions=(4, 1, 1))
ROD_AREA = 1.0e-4
LINEAR = {"large_deformation": False, "plasticity": False}
PLASTIC = Material(name="perfectly_plastic", youngs_modulus=200e9, poisson_ratio=0.3, density=7850.0,
                   yield_strength=250e6)
LIMIT_LOAD = PLASTIC.yield_strength * ROD_AREA


# ===================================================== results the study asks for (size limits)
def _events() -> dict[str, tuple[StudySpec, str]]:
    """Event studies with how their planned result count relates to what CalculiX writes."""
    push = PressureLoad(faces=faces("x1"), magnitude=-1.0e8)
    updown = Amplitude(name="updown", points=[(0.0, 0.0), (1.0, 1.0), (2.0, 0.25)])
    corner = Amplitude(name="updown", points=[(0.0, 0.0), (0.7, 1.0), (2.0, 0.25)])  # a corner between outputs
    timed = push.model_copy(update={"amplitude": "updown"})
    every_half = {"duration": 2.0, "output_interval": 0.5}
    knock = PressureLoad(faces=faces("x1"), magnitude=-1.0e6)
    hold = [Fixed(faces=faces("x0"))]
    short = {"duration": 1.0e-4, "output_interval": 2.0e-5}
    return {
        "static_linear_model": (study("nonlinear_static", supports=SLIDE, nonlinear=LINEAR, loads=[push]), "exact"),
        "static_large_deformation": (study("nonlinear_static", supports=SLIDE, loads=[push]), "at_most"),
        "quasi_static_linear": (study("quasi_static", supports=SLIDE, nonlinear=LINEAR, amplitudes=[updown],
                                      transient=every_half, loads=[timed]), "exact"),
        "quasi_static_large_deformation": (study("quasi_static", supports=SLIDE, amplitudes=[updown],
                                                 nonlinear={"plasticity": False}, transient=every_half,
                                                 loads=[timed]), "exact"),
        "quasi_static_corner_between_outputs": (study("quasi_static", supports=SLIDE, nonlinear=LINEAR,
                                                      amplitudes=[corner], transient=every_half, loads=[timed]),
                                                "exact"),
        "dynamic_implicit": (study("dynamic", supports=hold, nonlinear=LINEAR, transient=short, loads=[knock]), "exact"),
        "dynamic_explicit": (study("dynamic", supports=hold, nonlinear=LINEAR, transient={**short, "scheme": "explicit"},
                                   loads=[knock]), "near"),
    }


@pytest.mark.parametrize("name", list(_events()))
def test_planned_outputs_against_what_calculix_wrote(name):
    mesh = box_mesh(**ROD)
    spec, relation = _events()[name]
    planned = planned_outputs(spec, mesh, {1: STEEL})
    result = solve(spec, mesh, f"planned_{name}")
    written = len(result.steps)
    print(f"[measured] {name}: {planned} result(s) planned, {written} written "
          f"({result.provenance.model_extra['ccx_increments']} increments)")
    assert result.provenance.model_extra["results_planned"] == planned  # what the size limits were judged on
    assert check(result, "ccx_run").status == "pass"
    if relation == "exact":  # the deck names the output times
        assert written == planned
    elif relation == "at_most":  # counted at the initial increment; CalculiX grows it after easy increments
        assert 1 < written <= planned
    else:  # explicit: whole increments of CalculiX's own size, counted from the platform's estimate of it
        assert abs(written - planned) <= 1
    if name == "quasi_static_corner_between_outputs":
        assert [s.value for s in result.steps] == pytest.approx([0.5, 0.7, 1.0, 1.5, 2.0])


def test_planned_outputs_refuses_other_study_types():
    mesh = box_mesh(**ROD)
    with pytest.raises(NotSupportedError):
        planned_outputs(study("static", supports=SLIDE), mesh, {1: STEEL})


def test_planned_results_of_the_study_types_without_events():
    """One for a single step, one per mode plus the preload for buckling, every increment for transient heat."""
    mesh = box_mesh(**ROD)
    push = PressureLoad(faces=faces("x1"), magnitude=-1.0e8)
    static = solve(study("static", supports=SLIDE, loads=[push]), mesh, "planned_static")
    assert static.provenance.model_extra["results_planned"] == 1
    column = study("buckling", supports=[Fixed(faces=faces("x0"))], buckling={"n_modes": 3},
                   loads=[PressureLoad(faces=faces("x1"), magnitude=1.0e6)])
    assert solve(column, mesh, "planned_buckling").provenance.model_extra["results_planned"] == 4
    heat = study("thermal", thermal=[FixedTemperature(faces=faces("x0"), temperature=350.0)],
                 thermal_options={"transient": True}, transient={"duration": 10.0, "initial_increment": 1.0,
                                                                "output_interval": 5.0})
    warmed = solve(heat, mesh, "planned_transient")
    assert warmed.provenance.model_extra["results_planned"] == 10 and len(warmed.steps) == 2


def test_the_size_limits_follow_the_planned_results(monkeypatch):
    """Four results are asked for: the limits are met with room for four per node or element, and not with less."""
    mesh = box_mesh(**ROD)
    spec, _ = _events()["quasi_static_linear"]
    planned = planned_outputs(spec, mesh, {1: STEEL})
    assert planned == 4
    monkeypatch.setattr(solve_module, "NODE_PRINT_NODE_LIMIT", mesh.n_nodes * planned)
    monkeypatch.setattr(solve_module, "IP_STRESS_ELEMENT_LIMIT", mesh.n_tets * planned)
    fits = solve(spec, mesh, "limits_fit")
    extra = fits.provenance.model_extra
    assert extra["node_print"] is True and extra["ip_stress_print"] is True
    assert all("stress_ip" in s.elem_fields and s.meta["sources"]["displacement"] == "json" for s in fits.steps)
    assert not [c for c in fits.checks if c.name == "stress_ip_not_produced"]

    monkeypatch.setattr(solve_module, "NODE_PRINT_NODE_LIMIT", mesh.n_nodes * planned - 1)
    monkeypatch.setattr(solve_module, "IP_STRESS_ELEMENT_LIMIT", mesh.n_tets * planned - 1)
    over = solve(spec, mesh, "limits_over")
    extra = over.provenance.model_extra
    assert extra["node_print"] is False and extra["ip_stress_print"] is False and extra["results_planned"] == 4
    assert all("stress_ip" not in s.elem_fields and s.meta["sources"]["displacement"] == "frd" for s in over.steps)
    note = check(over, "stress_ip_not_produced")
    assert note.details == {"n_elements": mesh.n_tets, "results": 4, "limit": mesh.n_tets * planned - 1}
    assert f"{mesh.n_tets} elements times 4 result(s)" in note.message
    for a, b in zip(fits.steps, over.steps, strict=True):  # the same results, with the digits of the .frd file
        scale = float(np.abs(a.node_fields["displacement"]).max())
        assert np.abs(a.node_fields["displacement"] - b.node_fields["displacement"]).max() <= 2e-5 * scale


# ==================================================================== runs CalculiX stops part-way
def _assert_stopped(result, spec, mesh, folder, duration: float):
    """What every stopped event run must say; returns the ``ccx_run`` check."""
    assert_contract(result, mesh, spec)
    run = check(result, "ccx_run")
    assert run.status == "fail" and run.kind == "gate" and "stopped before the end" in run.message
    summary = result.summary
    assert summary["completed"] is False and summary["reached_quantity"] == "time"
    assert summary["stop_reason"] == run.details["reason"] and summary["stop_reason"].startswith("*ERROR")
    reached = summary["reached"]
    assert run.value == reached and run.limit == duration and 0.0 < reached < duration
    times = [s.value for s in result.steps]
    assert result.steps and all(s.kind == "time" and s.meta["converged"] for s in result.steps)
    assert times == sorted(times) and times[-1] <= reached * (1.0 + 1e-9)  # nothing from after the stop
    assert summary["times"] == times
    assert run.details["results"] == len(result.steps) and run.details["converged_increments"] >= len(result.steps)
    assert run.details["unconverged_results_dropped"] == 1  # the block CalculiX writes at the stop
    assert any("stopped early" in note for note in result.provenance.notes)
    assert (folder / "job.inp").is_file() and (folder / "job.log").is_file()
    return run


def test_quasi_static_event_above_the_plastic_limit_returns_what_converged():
    """The load ramps to 1.2 times the limit load over 2 s: CalculiX gives up when it gets there, at 2/1.2 s."""
    mesh = box_mesh(**ROD)
    duration, top = 2.0, 1.2 * LIMIT_LOAD
    spec = study("quasi_static", supports=SLIDE, material=PLASTIC,
                 amplitudes=[Amplitude(name="ramp", points=[(0.0, 0.0), (duration, 1.0)])],
                 transient={"duration": duration, "output_interval": 0.25},
                 loads=[ForceLoad(faces=faces("x1"), vector=(top, 0.0, 0.0), amplitude="ramp")])
    folder = run_dir("stop_quasi_static")
    result = run_ccx_study(mesh, spec, None, workdir=folder, threads=THREADS)
    _assert_stopped(result, spec, mesh, folder, duration)
    reached, at_limit = result.summary["reached"], duration / 1.2
    print(f"[measured] quasi-static event stopped at {reached:.6f} s; the limit load is reached at {at_limit:.6f} s; "
          f"{len(result.steps)} results up to {result.steps[-1].value:g} s")
    assert reached == pytest.approx(at_limit, rel=2e-3) and reached <= at_limit + 1e-6
    assert [s.value for s in result.steps] == pytest.approx([0.25 * k for k in range(1, 7)])  # 1.75 s is past the stop
    for step in result.steps:
        carried = float(step.node_fields["reaction_force"][:, 0].sum())
        assert carried == pytest.approx(-top * step.value / duration, rel=1e-4)
        assert step.elem_fields["stress_ip"][..., 0].max() <= PLASTIC.yield_strength * (1.0 + 1e-6)
    assert check(result, "force_balance").status == "pass"


def test_implicit_dynamic_event_that_runs_away_returns_what_converged():
    """A dead load 20 % above the limit load, held: the bar yields at 1.67 ms, stretches ever faster and the run ends.

    With inertia a load above the limit does not end the run by itself (measured: the ramp alone runs to its
    end). Held, the bar necks, carries less and less, and CalculiX finds no increment small enough.
    """
    mesh = box_mesh(**ROD)
    duration, ramp_end, top = 2.0e-2, 2.0e-3, 1.2 * LIMIT_LOAD
    spec = study("dynamic", supports=SLIDE, material=PLASTIC,
                 amplitudes=[Amplitude(name="ramp", points=[(0.0, 0.0), (ramp_end, 1.0), (duration, 1.0)])],
                 transient={"duration": duration, "output_interval": 1.0e-3},
                 loads=[ForceLoad(faces=faces("x1"), vector=(top, 0.0, 0.0), amplitude="ramp")])
    folder = run_dir("stop_dynamic")
    result = run_ccx_study(mesh, spec, None, workdir=folder, threads=THREADS)
    run = _assert_stopped(result, spec, mesh, folder, duration)
    reached, yields_at = result.summary["reached"], ramp_end / 1.2
    print(f"[measured] implicit dynamic event stopped at {reached:.6e} s ({run.details['converged_increments']} "
          f"increments); the bar yields at {yields_at:.6e} s; results at {[s.value for s in result.steps]}")
    assert yields_at < reached < 0.5 * duration  # it holds until it yields, and not for long after
    assert [s.value for s in result.steps][:1] == pytest.approx([1.0e-3])
    elastic = result.steps[0]  # 1 ms: 60 % of the limit load, slow against the bar's period of 80 microseconds
    carried = float(elastic.node_fields["reaction_force"][:, 0].sum())
    assert carried == pytest.approx(-top * 1.0e-3 / ramp_end, rel=0.05)
    balance = check(result, "force_balance")  # with inertia this is no balance: reported, not judged
    assert balance.kind == "note"


@pytest.mark.parametrize("scheme", ["explicit", "implicit"])
def test_velocities_are_the_rate_of_the_displacements(scheme):
    mesh = box_mesh(**ROD)
    ramp = Amplitude(name="ramp", points=[(0.0, 0.0), (4.0e-5, 1.0)])  # a sudden load rings faster than the outputs follow
    spec = study("dynamic", supports=[Fixed(faces=faces("x0"))], nonlinear=LINEAR, amplitudes=[ramp],
                 transient={"duration": 4.0e-5, "output_interval": 1.0e-6, "scheme": scheme},
                 loads=[PressureLoad(faces=faces("x1"), magnitude=-1.0e6, amplitude="ramp")])
    result = solve(spec, mesh, f"velocity_{scheme}")
    tip = mesh.face_nodes([spec.loads[0].faces.ids[0]]) if spec.loads[0].faces.by == "id" else np.flatnonzero(mesh.nodes[:, 0] > 0.0999)
    t = np.array([s.value for s in result.steps])
    u, v = (np.array([s.node_fields[name][tip, 0].mean() for s in result.steps]) for name in ("displacement", "velocity"))
    middle, rate = 0.5 * (v[1:] + v[:-1]), np.diff(u) / np.diff(t)
    print(f"[measured] {scheme}: tip speed up to {v.max():.4f} m/s, largest difference to du/dt {np.abs(middle - rate).max():.2e} m/s")
    assert v.max() > 0.01 and np.abs(middle - rate).max() < 0.05 * v.max()


def test_an_explicit_event_that_uses_up_its_increments_returns_what_it_computed(monkeypatch):
    """Explicit steps write no .sta rows; the results up to the stop are those of the run that goes to the end."""
    mesh = box_mesh(**ROD)
    duration = 1.0e-4
    spec = study("dynamic", supports=[Fixed(faces=faces("x0"))], nonlinear={**LINEAR, "max_increments": 60},
                 transient={"duration": duration, "output_interval": 5.0e-6, "scheme": "explicit"},
                 loads=[PressureLoad(faces=faces("x1"), magnitude=-1.0e6)])
    whole = solve(spec, mesh, "stop_explicit_whole")
    assert check(whole, "ccx_run").status == "pass"
    monkeypatch.setattr("fea.ccx.steps_nonlinear.DYNAMIC_INC_SAFETY", 0)  # INC is max_increments then: too few
    folder = run_dir("stop_explicit")
    result = run_ccx_study(mesh, spec, None, workdir=folder, threads=THREADS)
    run = check(result, "ccx_run")
    assert run.status == "fail" and "max. # of increments reached" in run.details["reason"]
    reached = result.summary["reached"]
    print(f"[measured] explicit event stopped at {reached:.4e} s of {duration:g} s after {run.details['converged_increments']} "
          f"increments; {len(result.steps)} of {len(whole.steps)} results kept")
    assert result.summary["completed"] is False and 0.0 < reached < duration
    assert 1 < len(result.steps) < len(whole.steps)
    # CalculiX writes nothing at such a stop: what is known is the last result before it
    assert result.steps[-1].value == reached and 0 < run.details["converged_increments"] <= 60
    for step, same in zip(result.steps, whole.steps, strict=False):
        assert step.value == same.value
        assert np.array_equal(step.node_fields["displacement"], same.node_fields["displacement"])


def test_a_load_briefly_above_the_limit_does_not_stop_an_implicit_dynamic_event():
    """The counterpart: a ramp that ends 5 % above the limit load runs to its end, the excess accelerating the bar.

    A static or quasi-static run has no answer above the limit load and stops there; with inertia there is one.
    """
    mesh = box_mesh(**ROD)
    duration = 2.0e-3
    spec = study("dynamic", supports=SLIDE, material=PLASTIC,
                 amplitudes=[Amplitude(name="ramp", points=[(0.0, 0.0), (duration, 1.0)])],
                 transient={"duration": duration, "output_interval": 5.0e-4},
                 loads=[ForceLoad(faces=faces("x1"), vector=(1.05 * LIMIT_LOAD, 0.0, 0.0), amplitude="ramp")])
    result = solve(spec, mesh, "ramp_dynamic")
    assert check(result, "ccx_run").status == "pass" and result.summary["completed"] is True
    assert [s.value for s in result.steps] == pytest.approx([5.0e-4 * k for k in range(1, 5)])
    stretch = [float(s.node_fields["displacement"][:, 0].max()) for s in result.steps]
    elastic = 0.1 * PLASTIC.yield_strength / PLASTIC.youngs_modulus  # the bar's stretch when it yields
    print(f"[measured] stretch at the result times {stretch} m; at first yield {elastic:.3e} m; "
          f"fields {sorted(result.steps[-1].node_fields)}")
    assert stretch[2] < elastic < stretch[3]  # still elastic at 1.5 ms, flowing at 2 ms
