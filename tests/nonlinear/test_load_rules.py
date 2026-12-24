"""The integration preset "calculix" takes CalculiX's rules for pressure and gravity, as the linear runner does; "standard" keeps its own."""

from __future__ import annotations

import numpy as np
import pytest
from nonlinear_helpers import assigned, faces, quarter_cylinder

from fea.core.materials import Material
from fea.core.study import (
    ForceLoad,
    Frictionless,
    Gravity,
    MomentLoad,
    NonlinearOptions,
    PressureLoad,
    SolverOptions,
    StudySpec,
)
from fea.fem.loads import assemble_loads
from fea.nonlinear.study import _loads, plan_study, run_nonlinear_study

STEEL = Material(name="steel", youngs_modulus=210e9, poisson_ratio=0.3, density=7850.0, plastic_curve=[(250e6, 0.0), (450e6, 0.1)])
#: Largest nodal difference between the two engines over the largest displacement, on one curved mesh. Measured: 7e-12 while
#: elastic and 3e-11 with yielding; with this engine's own pressure rule in place of CalculiX's it is 3.6e-4.
ELASTIC_TOL, PLASTIC_TOL = 1.0e-10, 1.0e-6


def curved():
    """A quarter of a thick cylinder with every node on true arcs (faces: 1 bore, 2 outside, 3 and 4 the cuts, 5 and 6 the ends)."""
    return quarter_cylinder(0.1, 0.2, 0.05, (3, 4, 1))


def study(preset: str, loads, *, large: bool = False, pressure_steps: float = 0.5) -> StudySpec:
    return StudySpec(name="rules", type="nonlinear_static", materials=[assigned(STEEL)],
                     supports=[Frictionless(faces=faces(k)) for k in (3, 4, 5, 6)], loads=loads,
                     nonlinear=NonlinearOptions(large_deformation=large, initial_increment=pressure_steps, max_increment=pressure_steps),
                     solver=SolverOptions(integration=preset))


def dead_load(mesh, spec: StudySpec) -> np.ndarray:
    return _loads(mesh, spec, {1: STEEL}, plan_study(spec)).dead


def test_dead_loads_follow_the_preset_as_in_the_linear_runner():
    from fea.studies.inhouse import Run, load_vector

    mesh = curved()
    press, weight = PressureLoad(faces=faces(1), magnitude=1e8), Gravity(acceleration=(0.0, 0.0, -9.81))
    force = ForceLoad(faces=faces(2), vector=(1e3, 5e2, 2e2))
    moment = MomentLoad(faces=faces(2), vector=(10.0, -20.0, 30.0))
    for loads in ([press], [weight], [force], [press, weight, force]):
        own, theirs = (dead_load(mesh, study(preset, loads)) for preset in ("standard", "calculix"))
        size = np.abs(own).max()
        # "standard" is the engine's own rule, to the last bit but the order of the sum
        spec = study("standard", loads)
        assert np.abs(own - assemble_loads(mesh, spec, {1: STEEL})).max() < 1e-14 * size
        spec = study("calculix", loads)
        assert np.abs(theirs - load_vector(Run(mesh, spec, {1: STEEL}), mesh, spec, {1: STEEL})).max() < 1e-12 * size
        split = np.abs(own - theirs).max() / size
        assert split == 0.0 if loads == [force] else 1e-5 < split < 0.1, (loads, split)
    # the deck of a CalculiX run holds this platform's nodal forces for a moment, as for a total force
    assert np.array_equal(dead_load(mesh, study("standard", [moment])), dead_load(mesh, study("calculix", [moment])))


def test_a_follower_pressure_follows_the_preset_too():
    mesh = curved()
    press = [PressureLoad(faces=faces(1), magnitude=1e8)]
    own, theirs = (_loads(mesh, spec, {1: STEEL}, plan_study(spec)).turning[0]
                   for spec in (study("standard", press, large=True), study("calculix", press, large=True)))
    assert (own.degree, theirs.degree) == (4, 2)
    still = np.zeros(mesh.n_dof)  # on the undeformed shape a follower pressure is the dead one, rule for rule
    for load, preset in ((own, "standard"), (theirs, "calculix")):
        dead = dead_load(mesh, study(preset, press))
        assert np.abs(load.evaluate(still) - dead).max() < 1e-12 * np.abs(dead).max()


def test_the_provenance_says_which_rules_were_used():
    mesh = curved()
    for preset, want in (("standard", {"surface": None, "body": None}), ("calculix", {"surface": 2, "body": 2})):
        spec = study(preset, [PressureLoad(faces=faces(1), magnitude=1e7)], pressure_steps=1.0)
        assert run_nonlinear_study(mesh, spec, {1: STEEL}).provenance.load_degrees == want


@pytest.mark.ccx
def test_a_yielding_cylinder_agrees_with_calculix_on_the_same_curved_mesh(tmp_path):
    from fea.studies.run import run_study

    mesh = curved()
    # half of the pressure keeps the bore elastic, all of it does not
    spec = study("calculix", [PressureLoad(faces=faces(1), magnitude=1.6e8)])
    spec = spec.model_copy(update={"nonlinear": spec.nonlinear.model_copy(update={"residual_tolerance": 1e-8, "correction_tolerance": 1e-8})})
    own = run_study(mesh, spec, {1: STEEL}, backend="inhouse", confidence=False)
    ccx = run_study(mesh, spec, {1: STEEL}, backend="ccx", confidence=False, workdir=tmp_path)
    assert [s.value for s in own.steps] == pytest.approx([0.5, 1.0]) and own.steps[1].elem_fields["plastic_strain_ip"].max() > 1e-4
    assert own.steps[0].elem_fields["plastic_strain_ip"].max() == 0.0
    found = []
    for step in own.steps:
        other = min(ccx.steps, key=lambda s: abs(s.value - step.value))
        assert other.value == pytest.approx(step.value, abs=1e-9)
        a, b = step.node_fields["displacement"], other.node_fields["displacement"]
        found.append(np.abs(a - b).max() / np.abs(b).max())
    assert found[0] < ELASTIC_TOL and found[1] < PLASTIC_TOL, found
    standard = run_study(mesh, study("standard", spec.loads), {1: STEEL}, backend="inhouse", confidence=False)
    b = min(ccx.steps, key=lambda s: abs(s.value - 0.5)).node_fields["displacement"]
    off = np.abs(standard.steps[0].node_fields["displacement"] - b).max() / np.abs(b).max()
    assert off > 1e3 * ELASTIC_TOL  # so the agreement above is the load rule's doing
