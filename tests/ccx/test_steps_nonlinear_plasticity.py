"""Plasticity through CalculiX: a bar pulled past yield, against the closed form.

The bar is in uniaxial stress (sliding supports on three faces), so the finite element answer is exact
up to the convergence tolerance and the seven digits CalculiX prints.
"""

from __future__ import annotations

import numpy as np
import pytest
import test_steps_nonlinear_helpers as h

from fea.ccx.steps_nonlinear import NonlinearControls, build_steps
from fea.core.materials import Material
from fea.core.study import Displacement, Frictionless, NonlinearOptions, PressureLoad
from fea.core.testing import BOX_FACES, box_mesh

pytestmark = pytest.mark.ccx

E, NU, YIELD, HARDENING = 200e9, 0.3, 250e6, 20e9  # Pa; HARDENING is the plastic modulus d(stress)/d(plastic strain)
LENGTH, SIDE = 0.1, 0.01  # m
AREA = SIDE * SIDE
#: Relative tolerance against the closed form (small strain).
TOL = 1e-4
#: With large deformation on, CalculiX uses a finite-strain model; at 0.5 % strain it differs from the
#: small-strain closed form by terms of the order of the strain.
TOL_FINITE_STRAIN = 1e-2
#: The last converged load factor of a force-controlled collapse run, relative to the limit load.
TOL_LIMIT = 1e-3

X0, X1, Y0, Z0 = BOX_FACES["x0"], BOX_FACES["x1"], BOX_FACES["y0"], BOX_FACES["z0"]
SLIDING = Frictionless(faces=h.faces(X0, Y0, Z0))


def hardening_material() -> Material:
    return Material(name="hardening", youngs_modulus=E, poisson_ratio=NU, density=7800.0,
                    plastic_curve=[(YIELD, 0.0), (YIELD + HARDENING * 0.5, 0.5)])


def perfectly_plastic_material() -> Material:
    return Material(name="perfect", youngs_modulus=E, poisson_ratio=NU, density=7800.0, yield_strength=YIELD)


def stress_of_strain(strain: np.ndarray) -> np.ndarray:
    """Uniaxial stress of the bilinear material under monotonic loading."""
    tangent = E * HARDENING / (E + HARDENING)
    return np.where(strain <= YIELD / E, E * strain, YIELD + tangent * (strain - YIELD / E))


def run_bar(material: Material, job: str, *, supports, loads=(), large_deformation: bool = False):
    mesh = box_mesh((LENGTH, SIDE, SIDE), (4, 1, 1))
    study = h.make_study("nonlinear_static", {1: material}, supports=list(supports), loads=list(loads),
                         nonlinear=NonlinearOptions(large_deformation=large_deformation))
    deck = build_steps(study, mesh, {1: material}, controls=NonlinearControls(ip_output=True))
    return h.run_deck(h.full_deck(mesh, {1: material}, study, deck), job)


def test_linear_hardening_bar_matches_the_closed_form():
    strain = 0.005
    run = run_bar(hardening_material(), "plastic_hardening",
                  supports=[SLIDING, Displacement(faces=h.faces(X1), ux=strain * LENGTH)])
    assert run.ok, run.stdout[-2000:]

    exact_stress = float(stress_of_strain(np.array(strain)))
    exact_plastic = (exact_stress - YIELD) / HARDENING
    stress = h.ip_values(run.last("stresses"))
    plastic = h.ip_values(run.last("equivalent plastic strain"))[:, 0]
    assert np.abs(stress[:, 0] - exact_stress).max() <= TOL * exact_stress
    assert np.abs(stress[:, 1:]).max() <= TOL * exact_stress  # uniaxial: nothing else
    assert np.abs(plastic - exact_plastic).max() <= TOL * exact_plastic

    # load-displacement curve: reaction on the held face at every increment
    blocks = run.find("total force", f"NF{X0}")
    times = np.array([b.time for b in blocks])
    force = np.array([-b.data[0, 0] for b in blocks])
    exact_force = stress_of_strain(times * strain) * AREA
    assert len(times) >= 5 and times[-1] == pytest.approx(1.0)
    assert np.abs(force - exact_force).max() <= TOL * exact_force.max()
    assert (times * strain > YIELD / E).sum() >= 3  # several points lie past yield
    print(f"\n{run.summary()}; stress {stress[:, 0].mean():.7e} Pa (exact {exact_stress:.7e}), "
          f"PEEQ {plastic.mean():.7e} (exact {exact_plastic:.7e})")


def test_large_deformation_changes_the_bar_only_by_the_order_of_the_strain():
    strain = 0.005
    run = run_bar(hardening_material(), "plastic_hardening_nlgeom", large_deformation=True,
                  supports=[SLIDING, Displacement(faces=h.faces(X1), ux=strain * LENGTH)])
    assert run.ok, run.stdout[-2000:]
    assert "NLGEOM" in (run.workdir / f"{run.job}.inp").read_text()
    exact_stress = float(stress_of_strain(np.array(strain)))
    stress = h.ip_values(run.last("stresses"))[:, 0]
    plastic = h.ip_values(run.last("equivalent plastic strain"))[:, 0]
    assert np.abs(stress - exact_stress).max() <= TOL_FINITE_STRAIN * exact_stress
    assert np.abs(plastic - (exact_stress - YIELD) / HARDENING).max() <= TOL_FINITE_STRAIN * (exact_stress - YIELD) / HARDENING
    assert np.abs(stress - exact_stress).max() > 1e-6 * exact_stress  # and it is a different model


def test_perfectly_plastic_bar_reaches_the_limit_load_under_displacement_control():
    run = run_bar(perfectly_plastic_material(), "plastic_limit_displacement",
                  supports=[SLIDING, Displacement(faces=h.faces(X1), ux=0.01 * LENGTH)])
    assert run.ok, run.stdout[-2000:]
    blocks = run.find("total force", f"NF{X0}")
    force = np.array([-b.data[0, 0] for b in blocks])
    limit = YIELD * AREA
    assert force[-1] == pytest.approx(limit, rel=TOL)
    assert force.max() <= limit * (1.0 + TOL)  # never above the limit load
    past_yield = np.array([b.time for b in blocks]) * 0.01 > YIELD / E
    assert past_yield.sum() >= 3 and np.allclose(force[past_yield], limit, rtol=TOL)
    stress = h.ip_values(run.last("stresses"))[:, 0]
    assert np.abs(stress - YIELD).max() <= TOL * YIELD


def test_force_beyond_the_limit_load_stops_at_the_limit_load():
    """Force control past the limit load cannot converge (CalculiX 2.24 has no arc-length method).

    With large deformation on, CalculiX cuts the increment back until it gives up; the last converged
    load is the limit load. The pressure follows the shrinking cross-section, so the collapse pressure
    is the yield stress itself.
    """
    overload = 1.2
    run = run_bar(perfectly_plastic_material(), "plastic_limit_force", large_deformation=True,
                  supports=[SLIDING], loads=[PressureLoad(faces=h.faces(X1), magnitude=-overload * YIELD)])
    assert not run.ok
    assert "too many cutbacks" in run.stdout
    last_factor = run.step_times[-1]
    assert last_factor * overload == pytest.approx(1.0, rel=TOL_LIMIT)
    print(f"\n{run.summary()}; last converged load factor {last_factor:.6f} (limit {1 / overload:.6f})")


def test_small_strain_force_control_past_the_limit_load_fails_before_it():
    """Without large deformation the fully plastic bar has a singular stiffness matrix.

    Measured on the MultiSolver build: MUMPS reports a singular matrix and CalculiX stops at once instead
    of cutting the increment back, so the last converged load can be well below the limit load.
    """
    overload = 1.2
    run = run_bar(perfectly_plastic_material(), "plastic_limit_force_small",
                  supports=[SLIDING], loads=[PressureLoad(faces=h.faces(X1), magnitude=-overload * YIELD)])
    assert not run.ok
    assert run.step_times[-1] * overload <= 1.0 + TOL_LIMIT
