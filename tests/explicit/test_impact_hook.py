"""The contact hook of the explicit engine: forces, the step bound, rollback and the energy record, with stand-in contact objects."""

import numpy as np
import pytest
from explicit_cases import dofs, material
from impact_cases import WallContact, contact_module_present, wall_setup

from fea.core.errors import NotSupportedError, SolverError
from fea.core.testing import BOX_FACES, box_mesh
from fea.explicit import (
    CONTACT_ENERGY_KEYS,
    ENERGY_KEYS,
    ContactSetup,
    ExplicitOptions,
    lumped_mass,
    run_explicit,
    solver,
)
from fea.explicit.contact_fake import FakeContact

pytestmark = pytest.mark.gpu

MAT = material()
NO_VISCOSITY = dict(bulk_viscosity_linear=0.0, bulk_viscosity_quadratic=0.0)
#: Spring of the fake contact [N/m per node]: 225 of them are a thousandth of the block's own stiffness, so it stays rigid.
SPRING = 2.0e4


def block(divisions=(4, 2, 2)):
    return box_mesh((0.1, 0.05, 0.05), divisions)


def springs(made, cls=FakeContact, k=SPRING):
    """Contact set-up that ties every node to its start position (the contact module's fake)."""
    def build(mesh, materials, *, device, dtype, mass, **_):
        made.append(cls(mesh.n_nodes, dtype, device, k=k, mass_min=float(np.min(mass))))
        return made[-1]

    return ContactSetup(builder=build)


def test_contact_forces_enter_the_step_and_the_energy_balance():
    mesh = block()
    mass = lumped_mass(mesh, {1: MAT})
    omega = np.sqrt(SPRING * mesh.n_nodes / mass.sum())  # a rigid block on n springs
    speed, made = 0.5, []
    result = run_explicit(mesh, {1: MAT}, duration=np.pi / omega, initial_velocity=(speed, 0.0, 0.0), output_interval=0.5 * np.pi / omega,
                          dtype="float64", options=ExplicitOptions(**NO_VISCOSITY), contact=springs(made))
    quarter, half = result.steps[1].node_fields, result.steps[2].node_fields
    assert quarter["displacement"][:, 0].mean() == pytest.approx(speed / omega, rel=2e-3)  # the turning point: amplitude v0 / omega
    assert abs(quarter["velocity"][:, 0].mean()) < 2e-3 * speed
    assert half["velocity"][:, 0].mean() == pytest.approx(-speed, rel=2e-3)  # half a period later it comes back as fast
    assert abs(half["displacement"][:, 0].mean()) < 2e-3 * speed / omega
    # the acceleration of a free node includes the contact force
    np.testing.assert_allclose(mass @ quarter["acceleration"][:, 0], -SPRING * quarter["displacement"][:, 0].sum(), rtol=1e-6)

    energy = result.energy
    assert tuple(energy) == ENERGY_KEYS + CONTACT_ENERGY_KEYS and len({len(v) for v in energy.values()}) == 1
    start = energy["kinetic"][0]
    np.testing.assert_allclose(energy["contact_work"], -energy["contact_penalty"], rtol=1e-12, atol=1e-12 * start)
    assert energy["contact_penalty"].max() == pytest.approx(start, rel=5e-3)  # at the turning point all of it is in the springs
    assert energy["balance_error"].max() < 1e-4 and energy["leapfrog_balance_error"].max() < 1e-7
    np.testing.assert_allclose(energy["total"], start, rtol=1e-4)  # kinetic + strain - contact work stays where it started
    assert np.array_equal(result.contact["time"], energy["time"]) and result.contact["active"].max() == mesh.n_nodes
    assert result.steps[1].meta["contact"]["active"] == mesh.n_nodes and "contact_work" in result.steps[1].meta
    assert any("fake contact" in note for note in result.notes) and not any(note.startswith("No contact") for note in result.notes)


def test_the_contact_step_bound_is_used_from_the_first_step():
    mesh = block()
    common = dict(duration=2.0e-5, initial_velocity=(0.5, 0.0, 0.0), output_interval=2.0e-5, dtype="float64")
    plain = run_explicit(mesh, {1: MAT}, **common)
    made = []
    stiff = 2.0e9  # N/m per node: stiff enough to matter for the step
    tied = run_explicit(mesh, {1: MAT}, contact=springs(made, k=stiff), **common)
    assert tied.stable_dt_estimate == pytest.approx(made[0].limit_dt(plain.stable_dt_estimate), rel=1e-12)
    assert tied.stable_dt_estimate < 0.9 * plain.stable_dt_estimate and tied.dt_max <= 0.9 * tied.stable_dt_estimate * (1 + 1e-9)
    assert tied.energy["leapfrog_balance_error"].max() < 1e-6  # and the run is stable with it


def test_contact_state_is_rolled_back_with_the_rest():
    rubber = material(name="rubber", E=10e6, nu=0.4, rho=1100.0)
    mesh = block((8, 4, 4))
    wall = dict(point=(0.1, 0.0, 0.0), normal=(-1.0, 0.0, 0.0))  # the far end of the block touches it at the start
    common = dict(duration=3.0e-3, initial_velocity=(20.0, 0.0, 0.0), output_interval=3.0e-3, dtype="float64")
    made = []
    chunked = run_explicit(mesh, {1: rubber}, options=ExplicitOptions(material_model="neo_hookean"),
                           contact=wall_setup("stand-in", made=made, **wall), **common)
    stepwise = run_explicit(mesh, {1: rubber}, options=ExplicitOptions(material_model="neo_hookean", max_chunk_steps=1),
                            contact=wall_setup("stand-in", **wall), **common)
    # the block is squashed against the wall, the stable step falls, and stretches of steps are repeated: the work the
    # contact object has summed must be taken back with them
    assert chunked.rollbacks >= 1 and stepwise.rollbacks == 0
    assert made[0].chunks > chunked.rollbacks + 3  # the search hook runs before the first forces and before every stretch
    start = chunked.energy["kinetic"][0]
    assert abs(chunked.energy["contact_work"][-1] - stepwise.energy["contact_work"][-1]) < 1e-4 * start  # measured 3e-6
    scale = np.abs(stepwise.steps[-1].node_fields["displacement"]).max()
    assert np.abs(chunked.steps[-1].node_fields["displacement"] - stepwise.steps[-1].node_fields["displacement"]).max() < 1e-3 * scale
    for run in (chunked, stepwise):
        assert run.energy["balance_error"].max() < 5e-3 and np.abs(run.energy["contact_energy_error"]).max() < 1e-3 * start
        assert run.steps[-1].node_fields["velocity"][:, 0].mean() < -15.0  # it came back (measured -17.4 of 20 m/s; the rest rings)


def test_a_held_node_in_contact_hands_the_contact_force_to_its_support():
    mesh = block()
    made = []
    held = dofs(mesh.face_nodes(BOX_FACES["x0"]))
    result = run_explicit(mesh, {1: MAT}, duration=2.0e-5, fixed_dofs=held, output_interval=2.0e-5, dtype="float64",
                          contact=wall_setup("stand-in", point=(1.0e-6, 0.0, 0.0), normal=(1.0, 0.0, 0.0), made=made))
    # the fixed face sits one micrometre behind the plane: the plane pushes it, the support holds it, nothing moves
    face = mesh.face_nodes(BOX_FACES["x0"])
    pushed = made[0].stiffness[face] * 1.0e-6
    last = result.steps[-1].node_fields
    np.testing.assert_allclose(last["reaction_force"][face, 0], -pushed, rtol=1e-9)
    assert np.abs(last["displacement"]).max() == 0.0 and result.energy["contact_work"][-1] == 0.0  # no work on held dofs
    assert result.contact["wall_force"][-1, 0, 0] == pytest.approx(pushed.sum(), rel=1e-12)


class Missing(FakeContact):
    def record(self):
        return super().record() | {"missed": 2}


class Releasing(FakeContact):
    def record(self):
        return super().record() | {"released": 3}


def test_a_search_that_missed_stops_the_run_and_released_nodes_are_reported():
    mesh = block()
    common = dict(duration=2.0e-5, initial_velocity=(0.5, 0.0, 0.0), output_interval=2.0e-5)
    with pytest.raises(SolverError) as info:
        run_explicit(mesh, {1: MAT}, contact=springs([], Missing), **common)
    assert info.value.code == "contact_search" and info.value.details["missed"] == 2 and info.value.partial is not None
    result = run_explicit(mesh, {1: MAT}, contact=springs([], Releasing), **common)
    assert any("3 node(s) went deeper" in note for note in result.notes) and result.contact["released"].max() == 3


def test_a_state_that_blows_up_inside_a_chunk_stops_the_run_with_its_reason(monkeypatch):
    """A stiffness that overflows gives a step bound of zero: there is no shorter step to repeat the chunk with."""
    advance = solver._Run.advance

    def overflowed(self, *args):
        return 0.0, advance(self, *args)[1]

    monkeypatch.setattr(solver._Run, "advance", overflowed)
    with pytest.raises(SolverError) as info:
        run_explicit(block(), {1: MAT}, duration=2.0e-5, output_interval=2.0e-5, contact=springs([]),
                     options=ExplicitOptions(material_model="neo_hookean"))
    assert info.value.code == "diverged" and info.value.partial.time_reached == 0.0


def test_contact_without_the_module_is_refused():
    if contact_module_present():
        pytest.skip("the contact module is present")
    with pytest.raises(NotSupportedError) as info:
        run_explicit(block(), {1: MAT}, duration=1.0e-5, output_interval=1.0e-5, contact=ContactSetup(walls=("a wall",)))
    assert info.value.code == "contact_not_available"


def test_runs_without_contact_are_unchanged():
    mesh = block()
    result = run_explicit(mesh, {1: MAT}, duration=2.0e-5, initial_velocity=(0.5, 0.0, 0.0), output_interval=2.0e-5)
    assert tuple(result.energy) == ENERGY_KEYS and result.contact == {} and "contact" not in result.steps[-1].meta
    assert isinstance(WallContact, type)
