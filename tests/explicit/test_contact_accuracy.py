"""Curved contact against Hertz: what the mesh, the facets and the penalty cost.

The ball has every surface node on the true sphere, so against a rigid plane the surface is exact at the nodes and only the mesh
and the penalty are wrong. Two like balls meeting head on are the same event by symmetry, with facets on both sides.
"""

import numpy as np
import pytest
from explicit_cases import material
from impact_cases import ball_mesh
from test_contact_support import body_nodes, merge, placed, rotation

from fea.explicit import ContactSetup, ExplicitOptions, run_explicit
from fea.explicit.contact import ContactOptions, RigidWall, SurfacePair
from fea.verify.analytic import hertz_impact

pytestmark = pytest.mark.gpu

RADIUS = 0.01
SOFT = material(name="soft", E=10e6, nu=0.3, rho=1000.0)
SPEED = 0.005 * np.sqrt(SOFT.youngs_modulus / SOFT.density)
HERTZ = hertz_impact(SPEED, RADIUS, SOFT.youngs_modulus, SOFT.poisson_ratio, SOFT.density, modulus_2=float("inf"))


def impact(divisions, penalty, onto):
    """Peak force and contact time over Hertz's, and the largest depth of a node over the approach of the ball."""
    contact_time = HERTZ["contact_time"]
    ball = ball_mesh(RADIUS, divisions, centre=(0.0, 0.0, RADIUS), focus=0.5)
    options = ContactOptions(penalty=penalty)
    if onto == "plane":
        mesh, v0 = ball, np.tile((0.0, 0.0, -SPEED), (ball.n_nodes, 1))
        setup, key, approaches = ContactSetup(walls=(RigidWall((0.0, 0.0, 0.0), (0.0, 0.0, 1.0)),), options=options), "wall_force", 1.0
    else:
        mesh = merge([placed(ball, rotation("z", 0.35)), ball_mesh(RADIUS, divisions, centre=(0.0, 0.0, -RADIUS), focus=0.5)])
        v0 = np.zeros((mesh.n_nodes, 3))
        v0[body_nodes(mesh, 1), 2], v0[body_nodes(mesh, 2), 2] = -SPEED, SPEED
        setup, key, approaches = ContactSetup(pairs=(SurfacePair([1], [2]),), options=options), "pair_force", 2.0
    result = run_explicit(mesh, {int(b): SOFT for b in mesh.body_ids()}, duration=1.3 * contact_time, initial_velocity=v0, output_interval=1.3 * contact_time,
                          options=ExplicitOptions(energy_interval=contact_time / 400), contact=setup)
    force, time = np.abs(result.contact[key][:, 0, 2]), result.contact["time"]
    touching = time[force > 1e-4 * force.max()]
    assert result.contact["missed"].sum() == 0 and result.contact["released"].max() == 0
    # the momentum is turned round whatever the penalty is
    assert np.trapezoid(force, time) == pytest.approx(HERTZ["impulse"], rel=0.005)
    return force.max() / HERTZ["peak_force"], (touching[-1] - touching[0]) / contact_time, result.contact["max_penetration"].max() / HERTZ["peak_approach"] / approaches


def test_facets_against_facets_give_the_impact_of_the_ball_on_a_plane():
    plane, balls = impact(6, 0.05, "plane"), impact(6, 0.05, "balls")
    assert plane[0] == pytest.approx(1.0, abs=0.08) and plane[1] == pytest.approx(1.0, abs=0.06)
    assert balls[0] == pytest.approx(plane[0], rel=0.04) and balls[1] == pytest.approx(plane[1], rel=0.03)


def test_a_softer_penalty_sinks_in_deeper_and_lowers_the_peak_force():
    # measured at 8 divisions: depth over approach 0.32, 0.093, 0.027 and peak force 0.999, 1.051, 1.060 of Hertz
    soft, default, stiff = (impact(8, penalty, "plane") for penalty in (0.01, 0.05, 0.2))
    assert soft[2] > 2.5 * default[2] > 2.5 * 2.5 * stiff[2]
    assert default[2] < 0.12
    assert soft[0] < default[0] < stiff[0] and soft[1] > default[1] > stiff[1]
    # the default costs under 2 % of the peak force against four times the stiffness
    assert default[0] == pytest.approx(stiff[0], rel=0.02)


@pytest.mark.slow
def test_the_penetration_goes_down_with_the_mesh():
    # the penalty stiffness of a node goes with its mass over the step squared: per area it grows as one over the element size
    depth = [impact(n, 0.05, "plane")[2] for n in (4, 8, 12)]
    assert depth[0] > 1.8 * depth[1] and depth[1] > 1.4 * depth[2]
