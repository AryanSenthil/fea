"""A thermal stress study in time through ``run_study`` on the in-house solver.

The numbers of the engine (``fea.fem.thermoelastic.solve_transient_thermal_stress``) are tested against closed forms
and CalculiX in ``tests/fem/test_thermoelastic.py``. Here: what the study result carries (steps, summary, checks,
provenance), one closed form through the whole path, and the confidence card.
"""

from __future__ import annotations

import json

import numpy as np
import pytest

from fea.core.geometry import BodiesById, FacesById
from fea.core.materials import Material
from fea.core.results import von_mises
from fea.core.study import (
    Amplitude,
    Fixed,
    FixedTemperature,
    Frictionless,
    HeatFlow,
    InternalHeat,
    MaterialAssignment,
    PressureLoad,
    SolverOptions,
    StudySpec,
    ThermalOptions,
    TransientOptions,
)
from fea.core.testing import BOX_FACES, box_mesh
from fea.studies.run import run_study, supported

E, NU, ALPHA, RHO, C_P, K_COND = 210e9, 0.3, 12e-6, 7850.0, 460.0, 50.0
METAL = Material(name="metal", youngs_modulus=E, poisson_ratio=NU, density=RHO, thermal_expansion=ALPHA, conductivity=K_COND,
                 specific_heat=C_P)
T_REF, T_START = 293.15, 300.0
SIZE = (0.2, 0.1, 0.1)


def faces(*keys: str) -> FacesById:
    return FacesById(ids=[BOX_FACES[k] for k in keys])


def study(*, duration: float, dt: float, interval: float | None = None, extra: dict | None = None, **kw) -> StudySpec:
    return StudySpec(
        name="in time", type="thermal_stress", materials=[MaterialAssignment(bodies=BodiesById(ids=[1]), material=METAL)],
        reference_temperature=T_REF, thermal_options=ThermalOptions(transient=True, initial_temperature=T_START),
        transient=TransientOptions(duration=duration, initial_increment=dt, output_interval=interval),
        solver=SolverOptions(extra=extra or {}), **kw)


@pytest.fixture(scope="module")
def mesh():
    return box_mesh(SIZE, (4, 2, 2))


def check(result, name: str):
    found = [c for c in result.checks if c.name == name]
    assert len(found) == 1, [c.name for c in result.checks]
    return found[0]


def test_a_blocked_block_heated_evenly(mesh):
    """T = T0 + P t / (rho c V) and the same pressure in every direction, at every kept time, to rounding."""
    power = 500.0
    spec = study(duration=100.0, dt=10.0, interval=20.0, supports=[Frictionless(faces=faces("x0", "x1", "y0", "y1", "z0", "z1"))],
                 thermal=[InternalHeat(bodies=BodiesById(ids=[1]), power=power)])
    assert {b: c.status for b, c in supported(spec, mesh)["thermal_stress"].items()} == {"inhouse": "yes", "ccx": "yes"}
    result = run_study(mesh, spec, {1: METAL}, confidence=False)
    assert result.provenance.backend == "inhouse-cpu"
    assert [(s.kind, s.value) for s in result.steps] == [("time", t) for t in (0.0, 20.0, 40.0, 60.0, 80.0, 100.0)]
    rate = power / (RHO * C_P * np.prod(SIZE))
    for step in result.steps:
        change = T_START + rate * step.value - T_REF
        want = -E * ALPHA * change / (1 - 2 * NU)
        assert np.abs(step.node_fields["temperature"] - (T_REF + change)).max() < 1e-9 * change
        assert np.abs(step.elem_fields["stress_ip"][..., :3] - want).max() < 1e-9 * abs(want)
        assert set(step.node_fields) == {"displacement", "temperature", "stress", "strain", "reaction_force", "reaction_heat",
                                         "heat_flux"}
        assert {"stress_ip", "strain_ip"} <= set(step.elem_fields) and step.meta["time_step"] == 10.0
    summary = result.summary
    assert summary["transient"] and summary["response"] == "static" and summary["temperature_source"] == "solved"
    assert summary["time_step"] == 10.0 and summary["n_steps"] == 10 and summary["end_time"] == 100.0
    assert summary["times"] == [0.0, 20.0, 40.0, 60.0, 80.0, 100.0]
    assert summary["max_temperature"] == pytest.approx(T_START + rate * 100.0, rel=1e-12)
    assert summary["max_temperature_over_time"] == summary["max_temperature"]
    assert summary["min_temperature_over_time"] == pytest.approx(T_START, rel=1e-12)
    # heat goes in and stays: the balance of the last step closes with the rate of stored heat
    assert summary["heat_in"] == pytest.approx(power, rel=1e-9) and summary["heat_stored_rate"] == pytest.approx(power, rel=1e-9)
    assert check(result, "thermal_balance").status == "pass" and check(result, "rigid_body_restraint").status == "pass"
    assert check(result, "solver_residual").status == "pass"
    assert "Worst of the 6 kept times" in check(result, "equilibrium").message
    timed = result.provenance.model_extra["transient"]
    assert timed["scheme"] == "backward_euler" and timed["response"] == "static" and timed["output_every"] == 2
    assert any("no mass enters" in note for note in result.provenance.notes)
    json.dumps(result.summary, allow_nan=False)


PULSE = Amplitude(name="pulse", points=[(0.0, 0.0), (20.0, 1.0), (40.0, 0.0), (100.0, 0.0)])


@pytest.fixture(scope="module")
def pulsed(mesh):
    """A clamped bar that is heated at its free end for a while and pressed on its side all the time."""
    spec = study(duration=100.0, dt=5.0, interval=10.0, supports=[Fixed(faces=faces("x0"))],
                 thermal=[FixedTemperature(faces=faces("x0"), temperature=T_START),
                          HeatFlow(faces=faces("x1"), power=2000.0, amplitude="pulse")],
                 loads=[PressureLoad(faces=faces("y1"), magnitude=1.0e5)], amplitudes=[PULSE])
    return spec, run_study(mesh, spec, {1: METAL})


def test_the_peaks_are_the_largest_over_the_kept_times(pulsed):
    """The heat comes and goes, so the hottest and the most stressed moment are inside the run, not at its end."""
    _, result = pulsed
    summary = result.summary
    stress = [float(von_mises(s.node_fields["stress"]).max()) for s in result.steps]
    moved = [float(np.linalg.norm(s.node_fields["displacement"], axis=1).max()) for s in result.steps]
    assert summary["max_von_mises"] == max(stress) and summary["max_von_mises_time"] == result.steps[int(np.argmax(stress))].value
    assert summary["max_displacement"] == max(moved) and summary["max_displacement_time"] == result.steps[int(np.argmax(moved))].value
    assert 20.0 <= summary["max_von_mises_time"] <= 60.0 and stress[-1] < 0.8 * max(stress)
    node = summary["max_von_mises_node"]
    at_peak = result.steps[int(np.argmax(stress))]
    assert von_mises(at_peak.node_fields["stress"])[node] == max(stress)
    assert summary["max_temperature_over_time"] > summary["max_temperature"] > T_START
    # the pressure acts in full from the start: the first step is its static answer at the initial temperature
    first = result.steps[0]
    assert np.abs(first.node_fields["temperature"] - T_START).max() == 0.0 and moved[0] > 0.0
    assert first.node_fields["reaction_force"].sum(axis=0) == pytest.approx([0.0, 1.0e5 * 0.2 * 0.1, 0.0], abs=1e-6)


def test_the_stress_error_is_estimated_for_the_last_time(pulsed, mesh):
    spec, result = pulsed
    assert [("stress_error" in s.elem_fields) for s in result.steps] == [False] * (len(result.steps) - 1) + [True]
    assert 0.0 < result.steps[-1].meta["stress_error_relative"] == result.summary["stress_error_relative"] < 1.0
    off = spec.model_copy(update={"solver": SolverOptions(extra={"error_estimate": False})})
    without = run_study(mesh, off, {1: METAL}, confidence=False)
    assert all("stress_error" not in s.elem_fields for s in without.steps) and without.summary["stress_error_relative"] is None
    assert np.array_equal(without.steps[-1].node_fields["displacement"], result.steps[-1].node_fields["displacement"])


def test_the_confidence_card_is_built(pulsed):
    """The card reads a result in time as it reads CalculiX's: the checks of the run are on it."""
    from fea.studies.confidence import card_text

    _, result = pulsed
    assert result.confidence is not None
    names = {c.name for c in result.confidence.checks}
    assert {"equilibrium", "thermal_balance", "solver_residual"} <= names, names
    assert card_text(result.confidence)


def test_a_given_temperature_still_means_one_static_step(mesh):
    spec = study(duration=10.0, dt=5.0, supports=[Fixed(faces=faces("x0"))],
                 thermal=[FixedTemperature(faces=faces("x0"), temperature=350.0)])
    given = run_study(mesh, spec, {1: METAL}, temperature=350.0, confidence=False)
    assert [(s.kind, s.value) for s in given.steps] == [("static", 1.0)] and given.summary["temperature_source"] == "given"
