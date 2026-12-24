"""Contact through the whole engine: energy over many bounces at the step the engine takes, and momentum between free bodies."""

import numpy as np
import pytest
from test_contact_support import body_nodes, merge, momentum, steel

from fea.core.testing import box_mesh
from fea.explicit import ContactSetup, ExplicitOptions, lumped_mass, run_explicit
from fea.explicit.contact import RigidWall, SurfacePair

pytestmark = pytest.mark.gpu

SIDE, GAP, SPEED = 0.02, 0.0005, 20.0
NO_DAMPING = {"bulk_viscosity_linear": 0.0, "bulk_viscosity_quadratic": 0.0}


def touches(impulse) -> int:
    """How often the impulse since the start (records, surfaces) began to grow: a hit between two records is seen too."""
    grows = np.diff(np.abs(impulse).sum(axis=1)) > 0.0
    return int((np.diff(np.concatenate([[0], grows.astype(int)])) == 1).sum())


@pytest.mark.parametrize("safety", [0.9, 0.99])
def test_an_elastic_block_between_two_walls_keeps_its_energy(safety):
    mesh = box_mesh((SIDE,) * 3, (3, 3, 3), origin=(0.0, 0.0, GAP))
    walls = (RigidWall((0.0, 0.0, 0.0), (0.0, 0.0, 1.0)), RigidWall((0.0, 0.0, SIDE + 2.0 * GAP), (0.0, 0.0, -1.0)))
    duration = 40 * 2.0 * GAP / SPEED
    result = run_explicit(mesh, {1: steel()}, duration=duration, initial_velocity=(0.0, 0.0, -SPEED), output_interval=duration, contact=ContactSetup(walls=walls),
                          options=ExplicitOptions(dt_safety=safety, energy_interval=duration / 600, energy_balance_limit=None, **NO_DAMPING))
    start = result.energy["kinetic"][0]
    assert touches(result.contact["wall_impulse"][:, :, 2]) > 20 and result.rollbacks == 0
    # measured over 60 crossings: -2.3 % at 0.9 of the limit and -2.1 % at 0.99
    assert np.abs(result.energy["contact_energy_error"]).max() < 0.04 * start
    assert result.energy["leapfrog_balance_error"].max() < 1.0e-5


@pytest.mark.parametrize("mu", [0.0, 0.3])
@pytest.mark.parametrize("dtype, tol", [("float32", 5.0e-6), ("float64", 1.0e-13)])
def test_free_bodies_keep_their_momentum_through_repeated_hits(mu, dtype, tol):
    heavy = {"density": 78000.0, "youngs_modulus": 2.0e12}
    mesh = merge([box_mesh((SIDE,) * 3, (3, 3, 3), origin=(0.0023, 0.0031, SIDE + GAP)), box_mesh((1.3 * SIDE, 1.3 * SIDE, SIDE), (4, 4, 3)),
                  box_mesh((1.3 * SIDE, 1.3 * SIDE, SIDE), (4, 4, 3), origin=(0.0, 0.0, 2.0 * (SIDE + GAP)))])
    materials = {1: steel(), 2: steel(**heavy), 3: steel(**heavy)}
    v0 = np.zeros((mesh.n_nodes, 3))
    v0[body_nodes(mesh, 1)] = (0.15 * SPEED, 0.0, -SPEED)
    duration = 20 * 2.0 * GAP / SPEED
    setup = ContactSetup(pairs=(SurfacePair([5], [12], friction=mu), SurfacePair([6], [17], friction=mu)))
    result = run_explicit(mesh, materials, duration=duration, initial_velocity=v0, output_interval=duration, dtype=dtype, contact=setup,
                          options=ExplicitOptions(energy_interval=duration / 400, energy_balance_limit=None, **NO_DAMPING))
    mass = lumped_mass(mesh, materials)
    before = momentum(mass, mesh.nodes, v0)[0]
    after = momentum(mass, mesh.nodes, result.steps[-1].node_fields["velocity"])[0]
    # About six hits: each turns part of the motion into vibration and drives the heavy blocks apart. One full bounce would pass on
    # twice the momentum the block came with; here it is over three times.
    passed_on = np.abs(result.contact["pair_impulse"][-1][:, 2]).sum()
    assert passed_on > 3.0 * abs(before[2]) and touches(result.contact["pair_impulse"][:, :, 2]) >= 4 and result.rollbacks == 0
    assert result.contact["released"].max() == 0 and result.contact["missed"].sum() == 0
    np.testing.assert_allclose(after, before, rtol=0.0, atol=tol * np.linalg.norm(before))
    friction = result.energy["contact_friction"][-1]
    assert (friction > 0.0) if mu else (friction == 0.0)
