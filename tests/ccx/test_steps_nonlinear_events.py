"""Quasi-static events through CalculiX: a load history with plasticity, against the closed form."""

from __future__ import annotations

import numpy as np
import pytest
import test_steps_nonlinear_helpers as h

from fea.ccx.steps_nonlinear import NonlinearControls, build_steps, output_times
from fea.core.materials import Material
from fea.core.study import (
    Amplitude,
    Displacement,
    Frictionless,
    NonlinearOptions,
    PressureLoad,
    TransientOptions,
)
from fea.core.testing import BOX_FACES, box_mesh

pytestmark = pytest.mark.ccx

E, NU, YIELD, HARDENING = 200e9, 0.3, 250e6, 20e9
LENGTH, SIDE = 0.1, 0.01
PEAK = 300e6  # Pa, above yield
#: Relative tolerance against the closed form (small strain).
TOL = 1e-4

X0, X1, Y0, Z0 = BOX_FACES["x0"], BOX_FACES["x1"], BOX_FACES["y0"], BOX_FACES["z0"]
MATERIAL = Material(name="hardening", youngs_modulus=E, poisson_ratio=NU, density=7800.0,
                    plastic_curve=[(YIELD, 0.0), (YIELD + HARDENING * 0.5, 0.5)])


def run_event(job: str, *, supports, loads, amplitudes, transient, nonlinear=None):
    mesh = box_mesh((LENGTH, SIDE, SIDE), (4, 1, 1))
    study = h.make_study("quasi_static", {1: MATERIAL}, supports=supports, loads=loads, amplitudes=amplitudes,
                         transient=transient, nonlinear=nonlinear or NonlinearOptions(large_deformation=False))
    deck = build_steps(study, mesh, {1: MATERIAL}, controls=NonlinearControls(ip_output=True))
    extra = f"*NODE PRINT, NSET={h.names.face_node_set(X1)}, TIME POINTS=TPOUT\nU\n"
    return study, h.run_deck(h.full_deck(mesh, {1: MATERIAL}, study, deck, extra_step=extra), job)


def test_pull_past_yield_and_release_leaves_the_plastic_strain():
    """Ramp a tension up to its peak at 0.7 s and down to zero at 2 s; the peak is not an output time."""
    history = Amplitude(name="up and down", points=[(0.0, 0.0), (0.7, 1.0), (2.0, 0.0)])
    study, run = run_event(
        "event_release",
        supports=[Frictionless(faces=h.faces(X0, Y0, Z0))],
        loads=[PressureLoad(faces=h.faces(X1), magnitude=-PEAK, amplitude="up and down")],
        amplitudes=[history],
        transient=TransientOptions(duration=2.0, initial_increment=0.3, output_interval=0.5),
    )
    assert run.ok, run.stdout[-2000:]
    expected_times = [0.5, 0.7, 1.0, 1.5, 2.0]
    assert output_times(study) == pytest.approx(expected_times)
    # CalculiX ended an increment on the load peak and wrote results at exactly the listed times
    assert any(abs(t - 0.7) < 1e-9 for t in run.step_times)
    assert sorted({b.time for b in run.find("stresses")}) == pytest.approx(expected_times)

    plastic_exact = (PEAK - YIELD) / HARDENING
    at_peak = [b for b in run.find("stresses") if abs(b.time - 0.7) < 1e-9][0]
    assert h.ip_values(at_peak)[:, 0] == pytest.approx(PEAK, rel=TOL)

    stress = h.ip_values(run.last("stresses"))
    plastic = h.ip_values(run.last("equivalent plastic strain"))[:, 0]
    strain = h.ip_values(run.last("strains"))
    end = run.last("displacements", h.names.face_node_set(X1)).data[:, 1]
    assert np.abs(stress).max() <= TOL * PEAK  # released: no stress is left
    assert plastic == pytest.approx(plastic_exact, rel=TOL)
    assert strain[:, 0] == pytest.approx(plastic_exact, rel=TOL)  # residual strain along the bar
    assert strain[:, 1] == pytest.approx(-0.5 * plastic_exact, rel=TOL)  # plastic flow keeps the volume
    assert end == pytest.approx(plastic_exact * LENGTH, rel=TOL)  # permanent elongation
    print(f"\n{run.summary()}; residual plastic strain {plastic.mean():.7e} (exact {plastic_exact:.7e}), "
          f"permanent elongation {end.mean():.7e} m (exact {plastic_exact * LENGTH:.7e})")


def test_prescribed_displacement_history_with_partial_unloading():
    """Stretch to 0.5 % strain, then come back to 0.4 %: the stress drops elastically."""
    strain_peak, back = 0.005, 0.8
    history = Amplitude(name="stretch", points=[(0.0, 0.0), (1.0, 1.0), (1.5, back)])
    _, run = run_event(
        "event_partial_unload",
        supports=[Frictionless(faces=h.faces(X0, Y0, Z0)),
                  Displacement(faces=h.faces(X1), ux=strain_peak * LENGTH, amplitude="stretch")],
        loads=[], amplitudes=[history],
        transient=TransientOptions(duration=1.5),
    )
    assert run.ok, run.stdout[-2000:]
    tangent = E * HARDENING / (E + HARDENING)
    stress_peak = YIELD + tangent * (strain_peak - YIELD / E)
    stress_end = stress_peak - E * (1.0 - back) * strain_peak
    plastic_exact = (stress_peak - YIELD) / HARDENING
    assert h.ip_values(run.last("stresses"))[:, 0] == pytest.approx(stress_end, rel=TOL)
    assert h.ip_values(run.last("equivalent plastic strain"))[:, 0] == pytest.approx(plastic_exact, rel=TOL)
    # default output: 20 even frames plus the amplitude corner at 1 s, which is not one of them
    assert len(run.find("stresses")) == 21
    assert any(abs(b.time - 1.0) < 1e-9 for b in run.find("stresses"))
    reaction = -run.last("total force", h.names.face_node_set(X0)).data[0, 0]
    assert reaction == pytest.approx(stress_end * SIDE * SIDE, rel=TOL)


def test_load_without_amplitude_ramps_over_the_event():
    """A load that names no amplitude grows linearly from zero to its value over the duration."""
    _, run = run_event(
        "event_ramp",
        supports=[Frictionless(faces=h.faces(X0, Y0, Z0))],
        loads=[PressureLoad(faces=h.faces(X1), magnitude=-200e6)], amplitudes=[],
        transient=TransientOptions(duration=4.0, output_interval=1.0),
    )
    assert run.ok, run.stdout[-2000:]
    blocks = run.find("stresses")
    assert [b.time for b in blocks] == pytest.approx([1.0, 2.0, 3.0, 4.0])
    for block in blocks:
        assert h.ip_values(block)[:, 0] == pytest.approx(200e6 * block.time / 4.0, rel=TOL)


def test_linear_event_is_written_as_one_step_per_frame_and_follows_its_histories():
    """Nothing nonlinear in the model: CalculiX would solve one increment and write the end state only."""
    elastic = Material(name="elastic", youngs_modulus=E, poisson_ratio=NU, density=7800.0)
    mesh = box_mesh((LENGTH, SIDE, SIDE), (4, 1, 1))
    stretch = Amplitude(name="stretch", points=[(0.0, 0.0), (0.3, 1.0), (1.0, -0.5)])
    strain = 1e-4
    study = h.make_study(
        "quasi_static", {1: elastic}, amplitudes=[stretch], nonlinear=NonlinearOptions(large_deformation=False),
        supports=[Frictionless(faces=h.faces(X0, Y0, Z0)), Displacement(faces=h.faces(X1), ux=strain * LENGTH, amplitude="stretch")],
        loads=[PressureLoad(faces=h.faces(BOX_FACES["y1"]), magnitude=-2e6)],  # no amplitude: ramps over the event
        transient=TransientOptions(duration=1.0, output_interval=0.25),
    )
    deck = build_steps(study, mesh, {1: elastic}, controls=NonlinearControls(ip_output=True))
    assert deck.step_text.count("*STEP") == 5
    run = h.run_deck(h.full_deck(mesh, {1: elastic}, study, deck), "event_linear")
    assert run.ok, run.stdout[-2000:]
    blocks = run.find("stresses")
    assert [b.time for b in blocks] == pytest.approx([0.25, 0.3, 0.5, 0.75, 1.0])
    for block in blocks:
        factor = np.interp(block.time, [0.0, 0.3, 1.0], [0.0, 1.0, -0.5])
        syy = 2e6 * block.time  # the ramped pull across the bar
        stress = h.ip_values(block)
        assert stress[:, 1] == pytest.approx(syy, rel=TOL)
        # the bar is held along x at the prescribed strain, free along z
        assert stress[:, 0] == pytest.approx(E * strain * factor + NU * syy, rel=TOL, abs=TOL * 2e6)
