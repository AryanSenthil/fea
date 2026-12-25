"""Transient thermal and thermal stress studies with ``solver.extra["adaptive_time_step"]`` through ``run_study``.

The stepper itself is tested against closed forms in ``tests/fem/test_thermal_adaptive.py``. Here: the option reaches
it, the result says what was done, and one closed form goes through the whole path for each kind of study.
"""

from __future__ import annotations

import json

import numpy as np
import pytest

from fea.core.errors import InputError
from fea.core.geometry import BodiesById, FacesById
from fea.core.materials import Material
from fea.core.study import (
    Convection,
    FixedTemperature,
    Frictionless,
    MaterialAssignment,
    SolverOptions,
    StudySpec,
    ThermalOptions,
    TransientOptions,
)
from fea.core.testing import BOX_FACES, box_mesh
from fea.fem import thermal
from fea.studies import extras, inhouse
from fea.studies.run import run_study

ALL = ("x0", "x1", "y0", "y1", "z0", "z1")


def faces(*keys: str) -> FacesById:
    return FacesById(ids=[BOX_FACES[k] for k in keys])


def study(kind: str, material: Material, *, duration: float, first: float, interval: float | None = None,
          extra: dict | None = None, start: float = 293.15, **kw) -> StudySpec:
    return StudySpec(
        name="adaptive", type=kind, materials=[MaterialAssignment(bodies=BodiesById(ids=[1]), material=material)],
        thermal_options=ThermalOptions(transient=True, initial_temperature=start), reference_temperature=293.15,
        transient=TransientOptions(duration=duration, initial_increment=first, output_interval=interval),
        solver=SolverOptions(extra={"adaptive_time_step": True, **(extra or {})}), **kw)


def check(result, name: str):
    found = [c for c in result.checks if c.name == name]
    assert len(found) == 1, [c.name for c in result.checks]
    return found[0]


def test_the_two_options_are_declared_once_and_agree():
    assert inhouse.EXTRA_DEFAULTS["adaptive_time_step"] is False
    assert inhouse.EXTRA_DEFAULTS["time_step_tolerance"] == thermal.ADAPTIVE_TOLERANCE == extras.LINEAR_OPTIONS["time_step_tolerance"][0]
    for kind, read in (("thermal", True), ("thermal_stress", True), ("static", False), ("modal", False)):
        keys = extras.keys_read("linear", kind)
        assert ("adaptive_time_step" in keys) is read and ("time_step_tolerance" in keys) is read


# ----------------------------------------------------------------- thermal
A, H_FILM, T_AIR, T_HOT = 0.01, 10.0, 300.0, 400.0
COPPER = Material(name="copper", youngs_modulus=110e9, poisson_ratio=0.34, density=8960.0, conductivity=400.0, specific_heat=385.0,
                  thermal_expansion=17e-6)
TAU = 8960.0 * 385.0 * A**3 / (H_FILM * 6 * A * A)


@pytest.fixture(scope="module")
def block():
    return box_mesh((A, A, A), (2, 2, 2))


def cooling(**kw) -> StudySpec:
    kw.setdefault("duration", 6 * TAU)
    kw.setdefault("first", TAU / 10)
    return study("thermal", COPPER, start=T_HOT,
                 thermal=[Convection(faces=faces(*ALL), coefficient=H_FILM, ambient_temperature=T_AIR)], **kw)


def test_a_cooling_block_with_a_step_that_adapts(block):
    """T - Ta = (T0 - Ta) exp(-t / tau), stored every half time constant; the steps in between grow."""
    result = run_study(block, cooling(interval=TAU / 2), {1: COPPER}, confidence=False)
    times = [s.value for s in result.steps]
    assert times == pytest.approx([TAU / 2 * k for k in range(13)], rel=1e-12)
    for step in result.steps:
        exact = T_AIR + (T_HOT - T_AIR) * np.exp(-step.value / TAU)
        assert np.abs(step.node_fields["temperature"] - exact).max() < 6e-3 * (T_HOT - T_AIR)
    summary = result.summary
    assert summary["transient"] and summary["adaptive_time_step"] and summary["time_step_tolerance"] == 1e-3
    assert summary["shortest_time_step"] < TAU / 50 and summary["longest_time_step"] >= TAU / 4
    assert summary["n_steps"] > len(times) and summary["time_steps_over_tolerance"] == 0
    assert summary["time_step"] == result.steps[-1].meta["time_step"] <= summary["longest_time_step"]
    assert check(result, "thermal_balance").status == "pass"  # of the last step, with the rate of that step
    assert result.provenance.options["adaptive_time_step"] is True and result.provenance.options["time_step_tolerance"] == 1e-3
    timed = result.provenance.model_extra["transient"]
    assert timed["adaptive_time_step"] and timed["output_every"] is None and timed["factorizations"] < summary["n_steps"] / 4
    assert any("the time step adapts" in note for note in result.provenance.notes)
    json.dumps(result.summary, allow_nan=False)


def test_without_the_option_the_steps_stay_equal(block):
    spec = cooling(duration=TAU, extra={"adaptive_time_step": False})
    result = run_study(block, spec, {1: COPPER}, confidence=False)
    assert [s.value for s in result.steps] == pytest.approx([TAU / 10 * k for k in range(11)])
    assert "adaptive_time_step" not in result.summary and result.provenance.model_extra["transient"]["adaptive_time_step"] is False
    assert [s.meta["time_step"] for s in result.steps] == pytest.approx([TAU / 10] * 11)


def test_a_tighter_tolerance_costs_steps_and_gains_accuracy(block):
    errors, counts = [], []
    for tolerance in (1e-2, 1e-4):
        result = run_study(block, cooling(extra={"time_step_tolerance": tolerance}), {1: COPPER}, confidence=False)
        worst = max(float(np.abs(s.node_fields["temperature"] - (T_AIR + (T_HOT - T_AIR) * np.exp(-s.value / TAU))).max())
                    for s in result.steps)
        errors.append(worst / (T_HOT - T_AIR))
        counts.append(result.summary["n_steps"])
    assert errors[1] < 0.2 * errors[0] and counts[1] > 4 * counts[0]


@pytest.mark.parametrize("extra", [{"adaptive_time_step": "yes"}, {"time_step_tolerance": 2.0}, {"time_step_tolerance": True},
                                   {"time_step_tolerance": 0}])
def test_a_bad_value_is_refused_by_name(block, extra):
    with pytest.raises(InputError) as err:
        run_study(block, cooling(extra=extra), {1: COPPER}, confidence=False)
    assert err.value.code == "bad_option" and next(iter(extra)) in str(err.value)


# ----------------------------------------------------------------- thermal stress
E, NU, ALPHA, RHO, C_P, K_COND = 210e9, 0.3, 12e-6, 7850.0, 460.0, 50.0
STEEL = Material(name="metal", youngs_modulus=E, poisson_ratio=NU, density=RHO, thermal_expansion=ALPHA, conductivity=K_COND,
                 specific_heat=C_P)


def slab_mean(fourier: float, terms: int = 400) -> float:
    """Mean of (T - T0) / (T1 - T0) in a slab with one face held at T1 from t = 0 and the other insulated."""
    n = 2 * np.arange(terms) + 1
    return float(1.0 - (8.0 / (np.pi * n) ** 2 * np.exp(-(n * np.pi / 2) ** 2 * fourier)).sum())


def test_a_wall_held_hot_loads_a_blocked_bar_with_a_step_that_adapts():
    """sigma = -E alpha (mean T - T_ref) / (1 - 2 nu), with the mean from the series of a slab, stored 16 times.

    With equal steps of the first length the early stored times are far off; the adaptive run starts with short steps.
    """
    L, hot, start, duration = 0.1, 400.0, 293.15, 240.0
    mesh = box_mesh((L, 0.02, 0.02), (16, 1, 1))
    diffusivity = K_COND / (RHO * C_P)
    conditions = dict(supports=[Frictionless(faces=faces(*ALL))], thermal=[FixedTemperature(faces=faces("x0"), temperature=hot)])
    worst = {}
    for adaptive in (True, False):
        spec = study("thermal_stress", STEEL, duration=duration, first=7.5, interval=15.0, start=start,
                     extra={"adaptive_time_step": adaptive}, **conditions)
        result = run_study(mesh, spec, {1: STEEL}, confidence=False)
        assert [s.value for s in result.steps] == pytest.approx([15.0 * k for k in range(17)])
        off = 0.0
        for step in result.steps[1:]:
            mean = start + (hot - start) * slab_mean(diffusivity * step.value / L**2)
            want = -E * ALPHA * (mean - 293.15) / (1 - 2 * NU)
            wall = step.node_fields["reaction_force"][mesh.face_nodes(BOX_FACES["x0"]), 0].sum() / 0.02**2
            off = max(off, abs(-wall - want) / (E * ALPHA * (hot - start) / (1 - 2 * NU)))
        worst[adaptive] = off
        if adaptive:
            assert result.summary["adaptive_time_step"] and result.summary["response"] == "static"
            assert result.summary["shortest_time_step"] < 1.0 and result.summary["n_steps"] > 32
            assert check(result, "thermal_balance").status == "pass"
            lengths = [s.meta["time_step"] for s in result.steps[1:]]
            assert lengths[0] < lengths[-1] and result.provenance.model_extra["transient"]["adaptive_time_step"]
    print(f"[measured] axial stress against the series, worst of 16 times: adaptive {worst[True]:.2e}, equal steps {worst[False]:.2e}")
    assert worst[True] < 4e-3 and worst[True] < 0.5 * worst[False]
