"""A run that starts strained: a support that holds a displacement from the first instant.

The nodes of such a support are on their prescribed value before the first step, so the body starts with strain energy
next to them. That energy is what the run starts with, not energy that appeared without a source.
"""

import math

import numpy as np
import pytest
from explicit_cases import dofs, material, skfem_matrices

from fea.core.geometry import BodiesById, FacesById
from fea.core.study import (
    Amplitude,
    Displacement,
    Fixed,
    MaterialAssignment,
    NonlinearOptions,
    SolverOptions,
    StudySpec,
    TransientOptions,
)
from fea.core.testing import BOX_FACES, box_mesh
from fea.explicit import ExplicitOptions, PrescribedMotion, run_explicit, run_explicit_study, supported

pytestmark = pytest.mark.gpu

E, RHO = 200e9, 7800.0
#: A bar whose axial motion is one-dimensional: no lateral strain.
BAR = material(name="bar", E=E, nu=0.0, rho=RHO)
NO_VISCOSITY = {"bulk_viscosity_linear": 0.0, "bulk_viscosity_quadratic": 0.0}
X0, X1 = BOX_FACES["x0"], BOX_FACES["x1"]
LENGTH, SIDE, PULL = 0.1, 0.0125, 2.0e-5
#: Strain energy of the first record against u K u / 2 with the stiffness matrix of scikit-fem (measured: 6e-16 in double
#: precision, 1.3e-7 in single).
START_TOL = {"float64": 1e-12, "float32": 1e-6}
#: The bar at rest against its closed forms: strain energy and support force (measured: 2e-11 and 1e-10 in double
#: precision, 1e-7 and 2e-7 in single); the displacement field (measured: 2.5e-6 of the pull, what is left of the motion).
REST_TOL = {"float64": 1e-8, "float32": 2e-6}
FIELD_TOL = 2e-5


def bar():
    mesh = box_mesh((LENGTH, SIDE, SIDE), (8, 1, 1))
    return mesh, np.flatnonzero(mesh.nodes[:, 0] < 1e-12), mesh.face_nodes(X1)


def pulled(mesh, held, moved, dtype, duration, **damping):
    return run_explicit(mesh, {1: BAR}, duration=duration, fixed_dofs=dofs(held), output_interval=duration, dtype=dtype,
                        prescribed=PrescribedMotion(dofs=3 * moved, amplitude=lambda t: 1.0, scale=PULL),
                        options=ExplicitOptions(**damping, **NO_VISCOSITY))


@pytest.mark.parametrize("dtype", ["float64", "float32"])
def test_a_bar_whose_end_is_pulled_at_once_keeps_the_energy_it_starts_with(dtype):
    """The end face is 20 micrometres out from the first instant, the other end is held and nothing is damped. The bar
    starts with the strain energy of that displacement field, u K u / 2, which is 19 times what it holds once the
    stretch is even; no work is done after the start, and the energy of the scheme stays what it was. (The run used to
    stop here: it measured the balance against the kinetic energy at the start alone.)"""
    mesh, held, moved = bar()
    stiff, _ = skfem_matrices(mesh, BAR)
    start = np.zeros((mesh.n_nodes, 3))
    start[moved, 0] = PULL
    expect = 0.5 * start.reshape(-1) @ (stiff @ start.reshape(-1))
    assert expect / (0.5 * E * SIDE**2 * PULL**2 / LENGTH) == pytest.approx(56.0 / 3.0, rel=1e-12)
    first = 0.5 * math.pi * math.sqrt(E / RHO) / LENGTH
    result = pulled(mesh, held, moved, dtype, 6.0 / first)
    energy = result.energy
    assert energy["strain"][0] == pytest.approx(expect, rel=START_TOL[dtype]) and energy["kinetic"][0] == 0.0
    assert np.all(energy["external"] == 0.0)  # the support holds still after the first instant
    assert energy["leapfrog_balance_error"].max() < 10.0 * START_TOL[dtype]  # measured: 2e-16, 1.5e-7
    # the energy at whole steps has the ripple of central differences, large here because the shock rings in the
    # fastest modes: 4.3 % of the starting energy
    assert 0.01 < energy["balance_error"].max() < 0.06
    assert energy["kinetic"][-1] > 0.1 * expect  # it rings


@pytest.mark.parametrize("dtype", ["float64", "float32"])
def test_with_damping_the_bar_comes_to_rest_evenly_stretched(dtype):
    """Mass damping takes out what the even stretch does not hold: the bar ends with E A d^2 / (2 L), the support pulls
    with E A d / L, and the loss is the starting energy less that."""
    mesh, held, moved = bar()
    first = 0.5 * math.pi * math.sqrt(E / RHO) / LENGTH
    result = pulled(mesh, held, moved, dtype, 17.0 / first, mass_damping=4.0 * first)
    energy, last = result.energy, result.steps[-1].node_fields
    rest = 0.5 * E * SIDE**2 * PULL**2 / LENGTH
    assert energy["strain"][-1] == pytest.approx(rest, rel=REST_TOL[dtype])
    assert last["reaction_force"][moved, 0].sum() == pytest.approx(E * SIDE**2 * PULL / LENGTH, rel=REST_TOL[dtype])
    assert np.abs(last["displacement"][:, 0] - PULL * mesh.nodes[:, 0] / LENGTH).max() / PULL < FIELD_TOL
    # the loss to mass damping is added up from the velocity of the half step: 7e-4 off at this step
    assert energy["damping"][-1] == pytest.approx(energy["strain"][0] - rest, rel=5e-3)
    assert energy["balance_error"].max() < 5e-3 and energy["kinetic"][-1] < 1e-10 * rest  # measured: 6.5e-4


def event(**support) -> StudySpec:
    faces = lambda *ids: FacesById(ids=list(ids))  # noqa: E731
    return StudySpec(
        name="pulled at once", type="dynamic", materials=[MaterialAssignment(bodies=BodiesById(ids=[1]), material="bar")],
        supports=[Fixed(faces=faces(X0)), Displacement(faces=faces(X1), ux=PULL, **support)],
        amplitudes=[Amplitude(name="ramp", points=[(0.0, 0.0), (2.0e-4, 1.0)])],
        transient=TransientOptions(scheme="explicit", duration=2.0e-4, output_interval=1.0e-4, rayleigh_alpha=1.0e5),
        nonlinear=NonlinearOptions(large_deformation=False), solver=SolverOptions(precision="double"))


def test_a_study_with_a_displacement_and_no_history_runs_and_says_what_that_means():
    mesh, _, moved = bar()
    study = event()
    assert supported(study, mesh=mesh, materials={1: BAR}) == (True, "")
    result = run_explicit_study(mesh, study, {1: BAR})
    assert np.all(result.steps[0].node_fields["displacement"][moved, 0] == PULL)  # there from the first instant
    said = [a for a in result.assumptions if "from the first instant" in a.text and "Support 1 has a displacement" in a.text]
    assert len(said) == 1 and said[0].topic == "support" and "shock" in said[0].text and "Give the support a history" in said[0].text
    start = result.summary["energy_history"]["strain"][0]
    assert f"{start:.3g} J of strain energy" in said[0].text and start > 10.0 * 0.5 * E * SIDE**2 * PULL**2 / LENGTH
    # with a history it starts unstrained, and nothing of the kind is said
    ramped = run_explicit_study(mesh, event(amplitude="ramp"), {1: BAR})
    assert ramped.summary["energy_history"]["strain"][0] == 0.0
    assert not any("from the first instant" in a.text and "displacement" in a.text for a in ramped.assumptions)
    # both end on the same stretch; the one pulled at once put 19 times the energy in and lost it to the damping
    for found in (result, ramped):
        assert found.steps[-1].node_fields["displacement"][moved, 0] == pytest.approx(PULL, rel=1e-12)
    assert result.summary["energy_history"]["damping"][-1] > 5.0 * ramped.summary["energy_history"]["damping"][-1]
