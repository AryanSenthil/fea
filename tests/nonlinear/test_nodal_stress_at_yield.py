"""A nonlinear static run past yield: no nodal stress above what the integration points hold, and the result says so.

Before, the fit that carries stresses to the nodes overshot in the yielded zone: 333 MPa at a node of the beam below, in
steel that yields at 250 MPa without hardening and holds 250.2 MPa at most at its integration points.
"""

import numpy as np
import pytest
from nonlinear_helpers import assigned, faces

from fea.core.materials import Material
from fea.core.results import von_mises
from fea.core.study import Fixed, ForceLoad, Frictionless, NonlinearOptions, SolverOptions, StudySpec
from fea.core.testing import box_mesh
from fea.nonlinear.recovery import to_nodes
from fea.nonlinear.study import run_nonlinear_study
from fea.results.yield_limit import CHECK_SMALL_STRAIN

E, NU, SY, H = 200e9, 0.3, 250e6, 10e9
EPP = Material(name="mild steel", youngs_modulus=E, poisson_ratio=NU, density=7800.0, yield_strength=SY)
HARDENING = Material(name="hardening", youngs_modulus=E, poisson_ratio=NU, density=7800.0, plastic_curve=[(SY, 0.0), (SY + H, 1.0)])
#: The fitted nodal peak of the beam at 600 N, which the result used to report (332.5 to 332.7 MPa).
OVERSHOOT = 1.3 * SY


def _beam(load: float, *, large: bool, plasticity: bool = True, material: Material = EPP):
    """A cantilever 200 x 20 x 10 mm, held at x = 0, with a force across its free end (first yield near 420 N)."""
    mesh = box_mesh((0.2, 0.02, 0.01), (16, 2, 2))
    study = StudySpec(name="beam", type="nonlinear_static", materials=[assigned(material)], supports=[Fixed(faces=faces(1))],
                      loads=[ForceLoad(faces=faces(2), vector=(0.0, 0.0, -load))],
                      nonlinear=NonlinearOptions(large_deformation=large, plasticity=plasticity), solver=SolverOptions(device="cpu"))
    return mesh, run_nonlinear_study(mesh, study, {1: material})


@pytest.mark.parametrize("large", [False, True])
def test_no_nodal_stress_is_above_what_the_integration_points_hold(large):
    mesh, result = _beam(600.0, large=large)
    summary = result.summary
    assert summary["max_plastic_strain"] > 0.0
    for step in result.steps:
        at_points = von_mises(step.elem_fields["stress_ip"]).max()
        fitted = to_nodes(mesh, step.elem_fields["stress_ip"])
        stress = step.node_fields["stress"]
        record = step.meta["yield_limit"]
        if not record["yielded"]:
            assert np.array_equal(stress, fitted)  # an elastic increment is exactly the fit
            continue
        ceiling = at_points if record["limit_from"]["1"] == "integration_points" else SY
        assert von_mises(stress).max() <= ceiling
        kept = von_mises(fitted) <= ceiling
        assert np.array_equal(stress[kept], fitted[kept])  # bit for bit where the material is below the limit
        assert stress[~kept, :3].mean(axis=1) == pytest.approx(fitted[~kept, :3].mean(axis=1), rel=1e-9)  # the mean stress stays
    last = result.steps[-1]
    assert von_mises(to_nodes(mesh, last.elem_fields["stress_ip"])).max() > OVERSHOOT  # what used to be reported
    assert summary["max_von_mises"] <= summary["max_von_mises_ip"] < 1.002 * SY
    assert summary["peak_stress_source"] == "integration_points"
    assert summary["yield_limit"]["nodal_peak_before"] > OVERSHOOT and summary["yield_limit"]["nodes_limited"] > 0
    notes = " ".join(result.provenance.notes)
    assert "were above what the material can carry and were cut back" in notes
    assert "Body 1 ('mild steel'): no hardening curve, so perfectly plastic at 250 MPa." in result.provenance.notes
    rows = [a for a in result.assumptions if a.text == "Body 1 ('mild steel'): no hardening curve, so perfectly plastic at 250 MPa."]
    assert len(rows) == 1 and rows[0].source == "default" and rows[0].topic == "material"


def test_a_fit_that_passes_the_yield_stress_before_a_point_yields_is_held_at_the_yield_stress():
    mesh, result = _beam(450.0, large=False)
    last = result.steps[-1]
    assert von_mises(last.elem_fields["stress_ip"]).max() < SY and result.summary["max_plastic_strain"] == 0.0
    assert von_mises(to_nodes(mesh, last.elem_fields["stress_ip"])).max() > 1.02 * SY
    assert result.summary["max_von_mises"] <= SY
    assert result.summary["peak_stress_source"] == "nodes" and result.summary["yield_limit"]["limit_from"] == {"1": "yield_stress"}
    # before: 'Material has yielded, ...' beside a largest plastic strain of 0
    assert result.summary["yield_limit"]["plastic_strain"] == 0.0
    said = [note for note in result.provenance.notes if "cut back" in note]
    assert len(said) == 1 and said[0].startswith("The fit that carries stresses to the nodes overshoots the yield stress: ")
    assert "No integration point has yielded yet on this mesh, so the plastic strain is 0." in said[0]
    assert not any("has yielded," in note for note in result.provenance.notes)


@pytest.mark.parametrize("plasticity", [True, False])
def test_a_run_that_stays_elastic_or_has_plasticity_off_keeps_the_fitted_stress(plasticity):
    mesh, result = _beam(200.0 if plasticity else 600.0, large=False, plasticity=plasticity)
    for step in result.steps:
        assert np.array_equal(step.node_fields["stress"], to_nodes(mesh, step.elem_fields["stress_ip"]))
    # changed in the fourth round: every result that reports a peak stress says where it was read
    assert result.summary["peak_stress_source"] == "nodes" and "yield_limit" not in result.summary
    assert not any("cut back" in note for note in result.provenance.notes)
    stated = [a.text for a in result.assumptions if "perfectly plastic at 250 MPa" in a.text]
    assert len(stated) == (1 if plasticity else 0)  # said for a run that could have yielded, not for one that could not
    if not plasticity:
        assert result.summary["max_von_mises"] > OVERSHOOT and CHECK_SMALL_STRAIN not in {c.name for c in result.checks}


def test_a_hardening_material_is_stated_with_its_curve():
    _, result = _beam(600.0, large=False, material=HARDENING)
    text = "Body 1 ('hardening'): hardens along its plastic curve, from 250 MPa to 10250 MPa at 1 plastic strain; past the last point the stress stays constant."
    assert text in result.provenance.notes and [a.source for a in result.assumptions if a.text == text] == ["owner"]
    assert result.summary["max_von_mises"] <= result.summary["max_von_mises_ip"]


def test_plastic_strain_far_beyond_small_strains_is_a_warning_when_large_deformation_is_off():
    """A bar pulled to 47 % plastic strain (linear hardening: plastic strain = (stress - yield) / H)."""
    mesh = box_mesh((2.0, 1.0, 1.0), (2, 1, 1))
    stress = SY + 0.47 * H
    study = StudySpec(
        name="bar", type="nonlinear_static", materials=[assigned(HARDENING)],
        supports=[Frictionless(faces=faces(1)), Frictionless(faces=faces(3)), Frictionless(faces=faces(5))],
        loads=[ForceLoad(faces=faces(2), vector=(stress, 0.0, 0.0))],
        nonlinear=NonlinearOptions(large_deformation=False, plasticity=True, initial_increment=0.1, max_increment=0.1),
        solver=SolverOptions(device="cpu"))
    result = run_nonlinear_study(mesh, study, {1: HARDENING})
    found = [c for c in result.checks if c.name == CHECK_SMALL_STRAIN]
    assert result.summary["max_plastic_strain"] == pytest.approx(0.47, rel=1e-6)
    assert len(found) == 1 and found[0].status == "warn" and found[0].value == pytest.approx(0.47, rel=1e-6)
    assert "reached 47 %" in found[0].message and "Switch nonlinear.large_deformation on" in found[0].message


def test_plastic_strain_within_small_strains_passes_and_large_deformation_has_no_such_limit():
    _, result = _beam(600.0, large=False)
    found = [c for c in result.checks if c.name == CHECK_SMALL_STRAIN]
    assert len(found) == 1 and found[0].status == "pass"
    _, finite = _beam(600.0, large=True)
    assert CHECK_SMALL_STRAIN not in {c.name for c in finite.checks}
