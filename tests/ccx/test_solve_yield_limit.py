"""A CalculiX run past yield: its nodal stress, fitted from the integration points, is held at what the material can carry.

Before, the beam below reported 333 MPa at a node of steel that yields at 250 MPa without hardening, while the largest stress
CalculiX printed at an integration point was 250.0 MPa.
"""

from __future__ import annotations

import numpy as np
import pytest

from fea.ccx import solve
from fea.core.geometry import BodiesById, FacesById
from fea.core.materials import Material
from fea.core.results import von_mises
from fea.core.study import Fixed, ForceLoad, MaterialAssignment, NonlinearOptions, SolverOptions, StudySpec
from fea.core.testing import BOX_FACES, box_mesh
from fea.results.yield_limit import CHECK_SMALL_STRAIN

pytestmark = pytest.mark.ccx

YIELD = 250e6
STEEL = Material(name="mild steel", youngs_modulus=200e9, poisson_ratio=0.3, density=7800.0, yield_strength=YIELD)
#: CalculiX prints seven digits: its integration points hold the yield stress to this.
PRINTED = 1e-6


def _beam(load: float, *, plasticity: bool = True, large: bool = False, tmp_path):
    """A cantilever 200 x 20 x 10 mm, held at x = 0, with a force across its free end (first yield near 420 N)."""
    mesh = box_mesh((0.2, 0.02, 0.01), (16, 2, 2))
    study = StudySpec(
        name="beam", type="nonlinear_static", materials=[MaterialAssignment(bodies=BodiesById(ids=[1]), material=STEEL)],
        supports=[Fixed(faces=FacesById(ids=[BOX_FACES["x0"]]))],
        loads=[ForceLoad(faces=FacesById(ids=[BOX_FACES["x1"]]), vector=(0.0, 0.0, -load))],
        nonlinear=NonlinearOptions(large_deformation=large, plasticity=plasticity), solver=SolverOptions(backend="ccx"))
    return solve.run_ccx_study(mesh, study, {1: STEEL}, workdir=tmp_path)


def test_no_nodal_stress_of_a_yielded_beam_is_above_what_the_integration_points_hold(tmp_path):
    result = _beam(600.0, tmp_path=tmp_path)
    summary = result.summary
    assert summary["max_plastic_strain"] > 0.0
    for step in result.steps:
        record = step.meta["yield_limit"]
        nodal, at_points = von_mises(step.node_fields["stress"]).max(), von_mises(step.elem_fields["stress_ip"]).max()
        assert record["nodal_peak"] == nodal
        if record["yielded"]:
            assert nodal <= at_points <= (1 + PRINTED) * YIELD
        else:  # an elastic increment keeps CalculiX's own fit, which is above its points and below yield
            assert record["nodes_limited"] == 0 and at_points < nodal < YIELD
    assert summary["yield_limit"]["nodal_peak_before"] > 1.3 * YIELD  # what used to be reported
    assert summary["max_von_mises"] <= summary["max_von_mises_ip"] <= (1 + PRINTED) * YIELD
    assert summary["peak_stress_source"] == "integration_points"
    notes = result.provenance.notes
    assert any("were above what the material can carry and were cut back" in note for note in notes)
    assert "MAT1 (mild steel): no hardening curve, so perfectly plastic at the yield strength 250 MPa (assumption)" in notes
    checks = {c.name: c for c in result.checks}
    assert checks[CHECK_SMALL_STRAIN].status == "pass"


def test_with_plasticity_off_calculix_keeps_its_fit_and_nothing_is_said_about_yield(tmp_path):
    result = _beam(600.0, plasticity=False, tmp_path=tmp_path)
    assert result.summary["max_von_mises"] > 1.3 * YIELD  # elastic: the material was told not to yield
    # changed in the fourth round: every result that reports a peak stress says where it was read
    assert result.summary["peak_stress_source"] == "nodes" and "yield_limit" not in result.summary
    assert all("yield_limit" not in step.meta for step in result.steps)
    assert CHECK_SMALL_STRAIN not in {c.name for c in result.checks}
    assert not any("cut back" in note for note in result.provenance.notes)


def test_large_deformation_has_the_limit_and_no_small_strain_check(tmp_path):
    result = _beam(600.0, large=True, tmp_path=tmp_path)
    last = result.steps[-1]
    assert np.all(von_mises(last.node_fields["stress"]) <= von_mises(last.elem_fields["stress_ip"]).max())
    assert result.summary["peak_stress_source"] == "integration_points"
    assert CHECK_SMALL_STRAIN not in {c.name for c in result.checks}


def test_plastic_strain_far_beyond_small_strains_is_a_warning_when_large_deformation_is_off(tmp_path):
    """A bar pulled to 47 % plastic strain (linear hardening: plastic strain = (stress - yield) / H)."""
    from fea.core.study import Frictionless

    hardening = 20e9
    material = Material(name="hardening", youngs_modulus=200e9, poisson_ratio=0.3, density=7800.0,
                        plastic_curve=[(YIELD, 0.0), (YIELD + hardening, 1.0)])
    mesh = box_mesh((0.1, 0.01, 0.01), (4, 1, 1))
    force = (YIELD + 0.47 * hardening) * 1e-4
    study = StudySpec(
        name="bar", type="nonlinear_static", materials=[MaterialAssignment(bodies=BodiesById(ids=[1]), material=material)],
        supports=[Frictionless(faces=FacesById(ids=[BOX_FACES[name] for name in ("x0", "y0", "z0")]))],
        loads=[ForceLoad(faces=FacesById(ids=[BOX_FACES["x1"]]), vector=(force, 0.0, 0.0))],
        nonlinear=NonlinearOptions(large_deformation=False, plasticity=True), solver=SolverOptions(backend="ccx"))
    result = solve.run_ccx_study(mesh, study, {1: material}, workdir=tmp_path)
    found = [c for c in result.checks if c.name == CHECK_SMALL_STRAIN]
    assert len(found) == 1 and found[0].status == "warn" and found[0].value == pytest.approx(0.47, rel=1e-3)
    assert "reached 47 %" in found[0].message and "Switch nonlinear.large_deformation on" in found[0].message
