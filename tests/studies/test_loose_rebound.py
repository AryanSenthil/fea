"""The figures of the statement about the bounce of a loose part (``loose_rebound``), measured with the explicit engine."""

import numpy as np
import pytest

from fea.core.materials import Material
from fea.core.testing import box_mesh
from fea.explicit import ContactSetup, ExplicitOptions, lumped_mass, run_explicit
from fea.explicit.contact import RigidWall
from fea.studies.assumptions import ENGINE_ASSUMPTIONS

STEEL = Material(name="steel", youngs_modulus=200e9, poisson_ratio=0.3, density=7800.0)
SIDE, ROOM, SPEED, STORED = 0.02, 2e-4, 5.0, 900


def flights(gap, share) -> list[float]:
    """A free cube at 5 m/s between two rigid walls, started ``gap`` off the lower one: the speed of each flight, as a share of 5 m/s."""
    mesh = box_mesh((SIDE,) * 3, (3, 3, 3), origin=(0.0, 0.0, gap))
    walls = (RigidWall((0, 0, 0), (0, 0, 1)), RigidWall((0, 0, SIDE + ROOM), (0, 0, -1)))
    run = run_explicit(mesh, {1: STEEL}, duration=8e-4, initial_velocity=(0, 0, -SPEED), output_interval=8e-4 / STORED,
                       contact=ContactSetup(walls=walls), options=ExplicitOptions(dt_safety=share, energy_balance_limit=None))
    mass = lumped_mass(mesh, {1: STEEL})
    v = np.array([mass @ s.node_fields["velocity"][:, 2] for s in run.steps]) / mass.sum() / SPEED
    out, i = [], 0
    while i < len(v) - 6:  # in flight the mean velocity stays the same
        if np.ptp(v[i:i + 6]) >= 2e-3:
            i += 1
            continue
        out.append(float(v[i:i + 6].mean()))
        i += 6
        while i < len(v) and abs(v[i] - out[-1]) < 4e-3:
            i += 1
    return out


@pytest.mark.parametrize("share", [0.9, 0.45])
def test_ten_bounces_agree_and_the_later_ones_do_not(share):
    """At the default time step and at half of it. The speeds after many hits are chaos: only that they differ is asserted."""
    runs = [flights(gap, share) for gap in np.linspace(1.0e-6, 2.2e-6, 5)]
    n = min(len(r) for r in runs)
    spread = np.ptp([r[:n] for r in runs], axis=0)
    assert n >= 13 and spread[:10].max() < 0.01 and spread[12:].max() > 0.25, spread
    text = next(e.text for e in ENGINE_ASSUMPTIONS if e.key == "loose_rebound")
    assert "within 1 % for ten hits" in text and "nothing in common" in text
