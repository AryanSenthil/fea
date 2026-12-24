"""Dynamic events through CalculiX: a free bar hit by a step end load.

The bar is 0.5 m long with Poisson ratio 0 and sliding supports on two sides, so the motion is the
one-dimensional wave equation: the front travels at ``c = sqrt(E / rho)``, reaches the far end at
``L / c`` and doubles the particle velocity there to ``2 p / (rho c)``.
"""

from __future__ import annotations

import math
import re

import numpy as np
import pytest
import test_steps_nonlinear_helpers as h

from fea.ccx.steps_nonlinear import (
    DEFAULT_DYNAMIC_INCREMENTS,
    DEFAULT_OUTPUT_FRAMES,
    NonlinearControls,
    build_steps,
    explicit_increment_estimate,
)
from fea.core.errors import NotSupportedError
from fea.core.materials import Material
from fea.core.study import Frictionless, NonlinearOptions, PressureLoad, TransientOptions
from fea.core.testing import BOX_FACES, box_mesh

pytestmark = pytest.mark.ccx

E, RHO = 200e9, 7800.0  # Pa, kg/m3
LENGTH, SIDE, DIVISIONS = 0.5, 0.02, 20  # m, m, elements along the bar
PRESSURE = 1e6  # Pa, pulling on the loaded end
SPEED = math.sqrt(E / RHO)  # m/s
TRANSIT = LENGTH / SPEED  # s
DURATION = 1.5 * TRANSIT
AREA = SIDE * SIDE
#: Arrival time of the wave front at the far end against ``L / c`` (measured: 0.4 % implicit, 2.2 % explicit).
ARRIVAL_TOL = 0.03
ARRIVAL_TOL_EXPLICIT = 0.04
#: Largest gap between strain plus kinetic energy and the work of the load, over the largest work
#: (measured: 1.0e-3 implicit without numerical damping, 6.4e-3 explicit).
ENERGY_TOL = 3e-3
ENERGY_TOL_EXPLICIT = 1.5e-2
#: Far-end velocity before 0.8 L/c over its value after the front has passed (measured: 0.15).
PRECURSOR_TOL = 0.25
#: Momentum of the bar against the closed form (measured: 4e-6).
MOMENTUM_TOL = 1e-4

X0, X1, Y0, Z0 = BOX_FACES["x0"], BOX_FACES["x1"], BOX_FACES["y0"], BOX_FACES["z0"]
MATERIAL = Material(name="steel", youngs_modulus=E, poisson_ratio=0.0, density=RHO)
NEAR, FAR = h.names.face_node_set(X1), h.names.face_node_set(X0)


def run_bar(job: str, transient: TransientOptions, controls: NonlinearControls | None = None, *, all_velocities=False):
    mesh = box_mesh((LENGTH, SIDE, SIDE), (DIVISIONS, 1, 1))
    study = h.make_study("dynamic", {1: MATERIAL}, supports=[Frictionless(faces=h.faces(Y0, Z0))],
                         loads=[PressureLoad(faces=h.faces(X1), magnitude=-PRESSURE)], transient=transient,
                         nonlinear=NonlinearOptions(large_deformation=False))
    deck = build_steps(study, mesh, {1: MATERIAL}, controls=controls)
    # CalculiX has one output rhythm per step: extra requests must repeat the parameters of the others
    when = re.search(r"^\*NODE FILE(.*)$", deck.step_text, re.MULTILINE).group(1)
    extra = f"*NODE PRINT, NSET={FAR}{when}\nU, V\n*NODE PRINT, NSET={NEAR}{when}\nU\n"
    if all_velocities:
        extra += f"*NODE PRINT, NSET={h.names.ALL_NODES}{when}\nV\n"
    run = h.run_deck(h.full_deck(mesh, {1: MATERIAL}, study, deck, extra_step=extra), job)
    assert run.ok, run.stdout[-2000:]
    return mesh, deck, run


def arrival_time(run) -> float:
    """Time at which the far end reaches half of its velocity after reflection, ``p / (rho c)``."""
    blocks = run.find("velocities", FAR)
    time = np.array([b.time for b in blocks])
    speed = np.array([abs(b.data[:, 1].mean()) for b in blocks])
    half = PRESSURE / (RHO * SPEED)
    first = int(np.argmax(speed > half))
    assert first > 0
    return float(np.interp(half, speed[first - 1 : first + 1], time[first - 1 : first + 1]))


def energy_gap(run) -> float:
    """Largest |strain + kinetic energy - work of the load| over the largest work."""
    strain = np.array([b.data[0, 0] for b in run.find("total internal energy")])
    kinetic = np.array([b.data[0, 0] for b in run.find("total kinetic energy")])
    work = PRESSURE * AREA * np.array([b.data[:, 1].mean() for b in run.find("displacements", NEAR)])
    assert len(strain) == len(kinetic) == len(work) > 0
    return float(np.abs(strain + kinetic - work).max() / work.max())


def momentum(mesh, run) -> float:
    """Momentum along the bar at the end, from the nodal velocities and the consistent mass of a straight C3D10."""
    v = h.node_table(run.last("velocities", h.names.ALL_NODES), mesh.n_nodes)[:, 0][mesh.tets]
    volume = np.abs(mesh.corner_volumes())
    return float(RHO * (volume * (-v[:, :4].sum(axis=1) / 20.0 + v[:, 4:].sum(axis=1) / 5.0)).sum())


def test_implicit_wave_reaches_the_far_end_on_time_and_conserves_energy():
    step = LENGTH / DIVISIONS / SPEED / 4.0  # a quarter of an element transit
    _, deck, run = run_bar("dynamic_implicit", TransientOptions(duration=DURATION, initial_increment=step, output_interval=step),
                           NonlinearControls(hht_alpha=0.0))
    assert "*DYNAMIC, ALPHA=0.0\n" in deck.step_text
    assert run.n_increments == 120 and run.n_cutbacks == 0  # CalculiX kept the increment it was given
    arrival = arrival_time(run)
    assert arrival == pytest.approx(TRANSIT, rel=ARRIVAL_TOL)
    # before the front arrives the far end only ripples (the consistent mass matrix lets short waves run ahead)
    early = [abs(b.data[:, 1].mean()) for b in run.find("velocities", FAR) if b.time < 0.8 * TRANSIT]
    assert max(early) < PRECURSOR_TOL * 2.0 * PRESSURE / (RHO * SPEED)
    gap = energy_gap(run)
    assert gap <= ENERGY_TOL
    print(f"\n{run.summary()}; arrival {arrival:.4e} s (L/c {TRANSIT:.4e} s, ratio {arrival / TRANSIT:.4f}); "
          f"largest energy gap {gap:.2e}")


def test_implicit_defaults_give_a_hundred_increments_twenty_frames_and_a_little_numerical_damping():
    _, deck, run = run_bar("dynamic_defaults", TransientOptions(duration=DURATION))
    assert "*DYNAMIC, ALPHA=-0.05\n" in deck.step_text
    assert run.n_increments == DEFAULT_DYNAMIC_INCREMENTS
    frames = run.find("total kinetic energy")
    assert len(frames) == DEFAULT_OUTPUT_FRAMES
    assert frames[-1].time == pytest.approx(DURATION, rel=1e-6)
    assert np.diff([b.time for b in frames]) == pytest.approx(DURATION / DEFAULT_OUTPUT_FRAMES, rel=1e-5)
    # numerical damping removes a little energy, never adds any
    strain, kinetic = run.last("total internal energy").data[0, 0], frames[-1].data[0, 0]
    work = PRESSURE * AREA * run.last("displacements", NEAR).data[:, 1].mean()
    assert 0.0 < (work - strain - kinetic) / work < 0.02


def test_mass_proportional_damping_slows_the_bar_as_the_closed_form_says():
    """With ``C = alpha M`` the momentum obeys ``dP/dt = F - alpha P`` exactly, whatever the waves do."""
    alpha = 3000.0  # 1/s
    step = LENGTH / DIVISIONS / SPEED / 2.0
    mesh, deck, run = run_bar(
        "dynamic_alpha_damping",
        TransientOptions(duration=DURATION, initial_increment=step, output_interval=DURATION / 3, rayleigh_alpha=alpha),
        NonlinearControls(hht_alpha=0.0), all_velocities=True,
    )
    assert "*DAMPING, ALPHA=3000.0, BETA=0.0\n" in deck.model_cards
    force = PRESSURE * AREA
    exact = force / alpha * (1.0 - math.exp(-alpha * DURATION))
    assert momentum(mesh, run) == pytest.approx(exact, rel=MOMENTUM_TOL)
    assert exact < 0.85 * force * DURATION  # the damping is not a small effect here


def test_stiffness_proportional_damping_takes_energy_but_no_momentum():
    step = LENGTH / DIVISIONS / SPEED / 2.0
    mesh, deck, run = run_bar(
        "dynamic_beta_damping",
        TransientOptions(duration=DURATION, initial_increment=step, output_interval=DURATION / 3, rayleigh_beta=2e-7),
        NonlinearControls(hht_alpha=0.0), all_velocities=True,
    )
    assert "*DAMPING, ALPHA=0.0, BETA=2e-07\n" in deck.model_cards
    assert momentum(mesh, run) == pytest.approx(PRESSURE * AREA * DURATION, rel=MOMENTUM_TOL)
    strain, kinetic = run.last("total internal energy").data[0, 0], run.last("total kinetic energy").data[0, 0]
    work = PRESSURE * AREA * run.last("displacements", NEAR).data[:, 1].mean()
    assert (work - strain - kinetic) / work > 0.01  # measured: 1.9 %


def test_explicit_wave_reaches_the_far_end_on_time_and_conserves_energy():
    step = LENGTH / DIVISIONS / SPEED / 2.0
    mesh, deck, run = run_bar("dynamic_explicit", TransientOptions(duration=DURATION, output_interval=step, scheme="explicit"))
    assert "*DYNAMIC, EXPLICIT\n" in deck.step_text
    # CalculiX states the increment it chose; the estimate used to size INC and the output rhythm agrees
    chosen = float(re.search(r"stable time increment:\s*(\S+)", run.stdout).group(1))
    assert explicit_increment_estimate(mesh, {1: MATERIAL}) == pytest.approx(chosen, rel=0.05)
    assert "the initial time" in run.stdout  # CalculiX warns that it ignores the initial increment
    frames = run.find("velocities", FAR)
    assert len(frames) >= 50 and frames[-1].time == pytest.approx(DURATION, rel=1e-6)
    arrival = arrival_time(run)
    assert arrival == pytest.approx(TRANSIT, rel=ARRIVAL_TOL_EXPLICIT)
    gap = energy_gap(run)
    assert gap <= ENERGY_TOL_EXPLICIT
    print(f"\nexplicit: {DURATION / chosen:.0f} increments of {chosen:.3e} s in {run.wall_s:.2f} s; "
          f"arrival ratio {arrival / TRANSIT:.4f}; largest energy gap {gap:.2e}")


def test_explicit_refuses_stiffness_proportional_damping():
    mesh = box_mesh((LENGTH, SIDE, SIDE), (4, 1, 1))
    study = h.make_study("dynamic", {1: MATERIAL}, loads=[PressureLoad(faces=h.faces(X1), magnitude=-PRESSURE)],
                         transient=TransientOptions(duration=DURATION, scheme="explicit", rayleigh_beta=1e-7))
    with pytest.raises(NotSupportedError) as err:
        build_steps(study, mesh, {1: MATERIAL})
    assert err.value.code == "explicit_beta_damping"
