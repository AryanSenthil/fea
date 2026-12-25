"""Impact on a rigid plane through the whole engine: an elastic bar, an elastic ball (Hertz, bounces), and the Taylor bar."""

import numpy as np
import pytest
from explicit_cases import material, quarter_cylinder
from impact_cases import ball_mesh

from fea.core.study import (
    BodiesById,
    FacesById,
    Frictionless,
    MaterialAssignment,
    SolverOptions,
    StudySpec,
    TransientOptions,
)
from fea.core.testing import BOX_FACES, box_mesh
from fea.explicit import ContactSetup, ExplicitOptions, lumped_mass, run_explicit, run_explicit_study
from fea.verify.analytic import bar_wall_impact, bouncing_ball, hertz_impact

contact = pytest.importorskip("fea.explicit.contact")
pytestmark = pytest.mark.gpu

# ---- the bar: measured with 40 cells along 200 mm: contact 0.01 to 2.06 L/c, mean force 0.9998, impulse 0.995, rebound 0.990
BAR_CONTACT_TIME_TOL = 0.05
BAR_FORCE_TOL = 0.01
BAR_IMPULSE_TOL = 0.01
BAR_REBOUND_TOL = 0.02
# ---- the ball (radius 10 mm, E 10 MPa, 0.5 m/s: contact radius 0.155 R, 7 wave transits during the contact).
# Measured on three meshes: peak force 0.98 to 1.075 of Hertz, contact time 0.975 to 1.03, rebound speed 0.999.
HERTZ_FORCE_TOL = 0.08
HERTZ_TIME_TOL = 0.05
SOFT = material(name="soft", E=10e6, nu=0.3, rho=1000.0)
BALL_RADIUS = 0.01
BALL_SPEED = 0.5
FLOOR = dict(point=(0.0, 0.0, 0.0), normal=(0.0, 0.0, 1.0))
# ---- the Taylor bar of the benchmark on a coarser mesh: through contact against the same run with the end held
ROD_LENGTH, ROD_RADIUS, ROD_SPEED, ROD_TIME = 32.4e-3, 3.2e-3, 227.0, 80e-6
ROD_SHORTENING_TOL = 0.01  # measured 0.1 % apart on the mesh of the benchmark test
ROD_WIDENING_TOL = 0.04  # measured 1.4 % apart there
ROD_IMPULSE_TOL = 0.12
#: Contact at points inside the surface triangles (solver.extra explicit_contact_scheme "points"): shortening against the run
#: with the end held, by (cells across the radius, cells along the rod). On the mesh of the test above it misses
#: ROD_SHORTENING_TOL (contact at nodes: -0.75 %); on a mesh half again as fine it is inside (contact at nodes: -0.12 %).
ROD_POINTS_SHORTENING = {(2, 20): -0.0128, (3, 30): -0.0060}
#: Why 'points' is further off (measured 2026-12-25). The measure above is the rod's length as the extent of all its nodes, so it
#: counts as rod what lies behind the wall: the depth of the foot in the wall, and mid-edge nodes of the crushed layer at the foot
#: that have come through the foot face. At the same penalty the foot is 0.52 times as stiff with contact at points as with
#: contact at nodes (test_contact_points.py), and it goes twice as deep. Largest depth [m], (nodes, points):
ROD_DEPTH = {(2, 20): (64.3e-6, 125.7e-6), (3, 30): (57.7e-6, 81.6e-6)}
#: The rod's length from the wall plane to its top takes that out. Shortening by it, against the run with the end held:
#: (nodes, points). Both methods are within 0.4 % on both meshes, and 'points' is the closer one.
ROD_TO_THE_WALL = {(2, 20): (0.0037, 0.0031), (3, 30): (0.0023, 0.0021)}
ROD_TO_THE_WALL_TOL = 0.005
#: With four times the penalty the foot of the coarse mesh goes 51 micrometres deep and the first measure is inside its limit.
ROD_POINTS_STIFFER = (4.0, -0.0053, 50.8e-6)


def test_an_elastic_bar_leaves_a_rigid_wall_after_two_transits_with_the_speed_it_came_with():
    length, width, speed, cells = 0.2, 0.01, 5.0, 40
    steel = material(name="steel", nu=0.0)
    ref = bar_wall_impact(length, steel.youngs_modulus, steel.density, speed, area=width * width)
    transit = ref["transit_time"]
    mesh = box_mesh((length, width, width), (cells, 2, 2))
    mass = lumped_mass(mesh, {1: steel})
    wall = contact.RigidWall(point=(0.0, 0.0, 0.0), normal=(1.0, 0.0, 0.0))
    result = run_explicit(mesh, {1: steel}, duration=3.0 * transit, initial_velocity=(-speed, 0.0, 0.0), output_interval=0.5 * transit,
                          options=ExplicitOptions(energy_interval=0.01 * transit), contact=ContactSetup(walls=(wall,)))
    time = result.contact["time"]
    force = result.contact["wall_force"][:, 0, 0]
    pushing = time[force > 0.05 * ref["wall_force"]]
    assert pushing[0] <= 0.02 * transit and pushing[-1] == pytest.approx(ref["contact_time"], rel=BAR_CONTACT_TIME_TOL)  # 2 L / c
    plateau = (time > 0.5 * transit) & (time < 1.5 * transit)
    assert force[plateau].mean() == pytest.approx(ref["wall_force"], rel=BAR_FORCE_TOL)  # rho c v A
    assert np.trapezoid(force, time) == pytest.approx(ref["impulse"], rel=BAR_IMPULSE_TOL)  # 2 m v
    assert np.abs(result.contact["wall_force"][:, 0, 1:]).max() < 1e-6 * ref["wall_force"]  # a frictionless wall pushes along its normal

    last = result.steps[-1].node_fields
    assert mass @ last["velocity"][:, 0] / mass.sum() == pytest.approx(ref["rebound_speed"], rel=BAR_REBOUND_TOL)
    middle = result.steps[2].node_fields  # at L / c the whole bar is at rest and compressed
    assert abs(mass @ middle["velocity"][:, 0]) / mass.sum() < 0.05 * speed  # measured 2.9 %: the front is a few elements wide
    inside = (mesh.nodes[:, 0] > 0.1 * length) & (mesh.nodes[:, 0] < 0.9 * length)
    assert middle["stress"][inside, 0].mean() == pytest.approx(ref["contact_stress"], rel=0.02)  # -rho c v

    energy = result.energy
    assert energy["balance_error"].max() < 1e-3 and np.abs(energy["contact_energy_error"]).max() < 1e-3 * energy["kinetic"][0]
    assert energy["contact_penalty"][-1] == 0.0 and result.contact["active"][-1] == 0  # it has left the wall
    assert result.contact["max_penetration"].max() < 5e-3 * length / cells and result.contact["released"].max() == 0  # 0.15 % of an element


@pytest.fixture(scope="module")
def ball_impact():
    ref = hertz_impact(BALL_SPEED, BALL_RADIUS, SOFT.youngs_modulus, SOFT.poisson_ratio, SOFT.density, modulus_2=float("inf"))
    mesh = ball_mesh(BALL_RADIUS, 6, centre=(0.0, 0.0, BALL_RADIUS), focus=0.5)  # 10,368 elements, small ones where it touches
    duration = 1.6 * ref["contact_time"]
    result = run_explicit(mesh, {1: SOFT}, duration=duration, initial_velocity=(0.0, 0.0, -BALL_SPEED), output_interval=duration / 4,
                          options=ExplicitOptions(energy_interval=ref["contact_time"] / 400),
                          contact=ContactSetup(walls=(contact.RigidWall(**FLOOR),)))
    return ref, mesh, result


def test_a_slow_ball_on_a_rigid_plane_follows_hertz_impact_theory(ball_impact):
    ref, mesh, result = ball_impact
    assert ref["wave_transits"] > 5.0 and ref["contact_to_radius"] < 0.2  # slow enough and a small enough contact for Hertz
    time, force = result.contact["time"], result.contact["wall_force"][:, 0, 2]
    assert force.max() == pytest.approx(ref["peak_force"], rel=HERTZ_FORCE_TOL)  # measured 0.981
    assert time[force.argmax()] == pytest.approx(ref["time_of_peak"], rel=0.1)
    touching = time[force > 1e-4 * force.max()]
    assert touching[-1] - touching[0] == pytest.approx(ref["contact_time"], rel=HERTZ_TIME_TOL)  # measured 0.9975
    assert np.trapezoid(force, time) == pytest.approx(ref["impulse"], rel=0.005)  # 2 m v
    # the shape of the pulse: the force at a quarter and at three quarters of the contact
    for part in (0.25, 0.75):
        assert np.interp(part * ref["contact_time"], time, force) == pytest.approx(float(ref["force"](part * ref["contact_time"])), rel=0.12)


def test_the_ball_leaves_as_fast_as_it_came_and_the_energy_is_accounted_for(ball_impact):
    ref, mesh, result = ball_impact
    mass = lumped_mass(mesh, {1: SOFT})
    assert mass.sum() == pytest.approx(ref["effective_mass"], rel=1e-4)
    rebound = mass @ result.steps[-1].node_fields["velocity"][:, 2] / mass.sum()
    assert rebound == pytest.approx(ref["rebound_speed"], rel=0.005)  # measured 0.9994: next to nothing is left as vibration
    energy = result.energy
    start = energy["kinetic"][0]
    assert energy["balance_error"].max() < 1e-4 and np.abs(energy["contact_energy_error"]).max() < 1e-4 * start
    assert energy["strain"].max() > 0.8 * start  # at the turning point the energy is in the squashed ball, not in the penalty springs
    assert energy["contact_penalty"].max() < 0.15 * start  # measured 0.114
    seen = result.contact
    assert seen["max_penetration"].max() < 0.2 * ref["peak_approach"]  # measured 0.13: the penalty takes a small share of the approach
    assert seen["active"].max() > 20 and seen["released"].max() == 0 and seen["missed"].max() == 0


def test_a_dropped_ball_bounces_back_to_its_height_again_and_again():
    hertz = hertz_impact(BALL_SPEED, BALL_RADIUS, SOFT.youngs_modulus, SOFT.poisson_ratio, SOFT.density, modulus_2=float("inf"))
    flights, bounces = 12.0, 3  # a flight lasts 12 contact times
    gravity = 2.0 * BALL_SPEED / (flights * hertz["contact_time"])
    drop = BALL_SPEED**2 / (2.0 * gravity)
    ideal = bouncing_ball(drop, 1.0, gravity=gravity, bounces=bounces)
    mesh = ball_mesh(BALL_RADIUS, 4, centre=(0.0, 0.0, BALL_RADIUS + drop))
    mass = lumped_mass(mesh, {1: SOFT})
    duration = ideal[f"apex_time_{bounces}"] + bounces * hertz["contact_time"]
    result = run_explicit(mesh, {1: SOFT}, duration=duration, output_interval=duration / 300,
                          options=ExplicitOptions(body_acceleration=(0.0, 0.0, -gravity), energy_interval=hertz["contact_time"] / 20),
                          contact=ContactSetup(walls=(contact.RigidWall(**FLOOR),)))
    time, force = result.contact["time"], result.contact["wall_force"][:, 0, 2]
    on = force > 0.0
    starts, ends = time[1:][on[1:] & ~on[:-1]], time[1:][~on[1:] & on[:-1]]
    assert len(starts) == len(ends) == bounces
    assert starts[0] == pytest.approx(ideal["impact_time_1"], rel=0.01)  # sqrt(2 h / g)
    lasting = ends - starts
    assert np.allclose(lasting, hertz["contact_time"], rtol=0.1)  # measured 1.04 on this coarse ball, with its weight on it
    # each later impact comes one flight and one contact after the one before
    assert np.allclose(np.diff(starts), 2.0 * BALL_SPEED / gravity + lasting[:-1], rtol=0.01)

    times = np.array([s.value for s in result.steps])
    height = drop + np.array([mass @ s.node_fields["displacement"][:, 2] / mass.sum() for s in result.steps])
    apex = np.array([height[(times > a) & (times < b)].max() for a, b in zip(ends, [*starts[1:], np.inf], strict=True)])
    assert np.all(apex < drop) and np.all(apex > 0.98 * drop)  # measured 0.996, 0.993, 0.992: a little goes into ringing
    energy = result.energy
    assert energy["balance_error"].max() < 5e-3  # largest at the top of a flight, where every energy is next to nothing
    falling = 0.5 * mass.sum() * BALL_SPEED**2
    assert np.abs(energy["total"]).max() < 1e-4 * falling  # in joules: a hundred-thousandth of the energy it hits with
    assert np.abs(energy["contact_energy_error"]).max() < 1e-3 * falling and result.contact["released"].max() == 0
    assert energy["external"][-1] == pytest.approx(mass.sum() * gravity * (drop - height[-1]), rel=1e-3)  # the work of gravity


def taylor_study(held: bool, scheme: str | None = None, penalty: float | None = None) -> StudySpec:
    copper = material(name="copper, perfectly plastic", E=110e9, nu=0.3, rho=8970.0, yield_strength=314e6)
    planes = ("x0", "y0", "z0") if held else ("x0", "y0")  # two symmetry planes, and the wall as a support or as contact
    extra = {} if held else {"explicit_rigid_walls": [{"point": [0.0, 0.0, 0.0], "normal": [0.0, 0.0, 1.0], "name": "anvil"}]}
    if scheme is not None:
        extra["explicit_contact_scheme"] = scheme
    if penalty is not None:
        extra["explicit_contact_penalty"] = penalty
    return StudySpec(
        name="copper rod against a wall", type="dynamic", materials=[MaterialAssignment(bodies=BodiesById(ids=[1]), material=copper)],
        supports=[Frictionless(faces=FacesById(ids=[BOX_FACES[f]])) for f in planes],
        transient=TransientOptions(duration=ROD_TIME, output_interval=ROD_TIME / 4, scheme="explicit"),
        solver=SolverOptions(extra={"explicit_initial_velocity": [0.0, 0.0, -ROD_SPEED], **extra}))


def test_the_taylor_bar_against_a_rigid_wall_through_contact_matches_the_run_with_its_end_held():
    copper = taylor_study(True).materials[0].material
    mesh = quarter_cylinder(ROD_RADIUS, ROD_LENGTH, 2, 20)
    foot = mesh.face_nodes(BOX_FACES["z0"])
    shapes = {}
    for held in (True, False):
        result = run_explicit_study(mesh, taylor_study(held), {1: copper})
        shape = mesh.nodes + result.steps[-1].node_fields["displacement"]
        shapes[held] = (ROD_LENGTH - np.ptp(shape[:, 2]), np.hypot(shape[foot, 0], shape[foot, 1]).max() - ROD_RADIUS)
        assert result.summary["completed"] and {c.name: c.status for c in result.checks}["energy_balance"] == "pass"
    assert shapes[False][0] == pytest.approx(shapes[True][0], rel=ROD_SHORTENING_TOL)
    assert shapes[False][1] == pytest.approx(shapes[True][1], rel=ROD_WIDENING_TOL)
    to_the_wall = (ROD_LENGTH - shape[:, 2].max()) / shapes[True][0] - 1.0  # the rod's length from the wall plane to its top
    print(f"[measured] Taylor bar (2, 20), contact at nodes: shortening to the wall plane {100 * to_the_wall:+.2f} % against the held end, "
          f"depth {1e6 * result.summary['contact']['max_penetration']:.1f} um")
    assert to_the_wall == pytest.approx(ROD_TO_THE_WALL[2, 20][0], abs=1e-3) and 0.0 < to_the_wall < ROD_TO_THE_WALL_TOL
    assert result.summary["contact"]["max_penetration"] == pytest.approx(ROD_DEPTH[2, 20][0], rel=0.1)

    summary, status = result.summary, {c.name: c.status for c in result.checks}
    assert status["contact_penetration"] == status["contact_energy"] == status["contact_released"] == "pass"
    anvil = summary["contact"]["walls"][0]
    assert anvil["name"] == "anvil" and anvil["peak_force"] > 0.0 and anvil["peak_time"] < 0.05 * ROD_TIME  # the first shock is the largest
    mass = lumped_mass(mesh, {1: copper})
    lost = mass.sum() * ROD_SPEED + mass @ result.steps[-1].node_fields["velocity"][:, 2]
    # the wall took the momentum the rod has lost. The summary integrates the wall force over its records, and on a
    # flowing foot that force chatters from step to step: measured 6.8 % above the momentum here, 1.6 % below on the finer mesh
    assert anvil["impulse"][2] == pytest.approx(lost, rel=ROD_IMPULSE_TOL)
    shape = mesh.nodes + result.steps[-1].node_fields["displacement"]
    assert shape[foot, 2].min() > -summary["contact"]["max_penetration"] * (1 + 1e-6)  # nothing went through the wall
    assert shape[foot, 2].max() > 1e-5  # and the rim of the foot has lifted off it, which a held end cannot do


@pytest.mark.parametrize("cells", list(ROD_POINTS_SHORTENING))
def test_the_taylor_bar_with_contact_at_points_shortens_less_than_with_its_end_held(cells):
    """The number quoted for the contact method 'points': 1.28 % less shortening than the held end, against a limit of 1 %.

    It is a miss of the coarse mesh: with three cells across the radius the same comparison is 0.6 % apart.

    The cause is the depth of the foot in the wall, which this measure counts as rod (see ROD_DEPTH): measured from the wall
    plane the rod is as long as with contact at nodes, 0.31 % and 0.21 % from the held end.
    """
    copper = taylor_study(True).materials[0].material
    mesh = quarter_cylinder(ROD_RADIUS, ROD_LENGTH, *cells)
    shortening = {}
    for held in (True, False):
        result = run_explicit_study(mesh, taylor_study(held, None if held else "points"), {1: copper})
        shape = mesh.nodes + result.steps[-1].node_fields["displacement"]
        shortening[held] = ROD_LENGTH - np.ptp(shape[:, 2])
        assert result.summary["completed"] and {c.name: c.status for c in result.checks}["energy_balance"] == "pass"
    assert result.summary["contact"]["setup"]["scheme"] == "points"
    apart = shortening[False] / shortening[True] - 1.0
    print(f"[measured] Taylor bar {cells}, contact at points against the held end: shortening {100 * apart:+.2f} %")
    assert apart == pytest.approx(ROD_POINTS_SHORTENING[cells], abs=1.5e-3)
    assert (abs(apart) > ROD_SHORTENING_TOL) == (cells == (2, 20))
    to_the_wall = (ROD_LENGTH - shape[:, 2].max()) / shortening[True] - 1.0
    depth = result.summary["contact"]["max_penetration"]
    print(f"[measured] Taylor bar {cells}, contact at points: shortening to the wall plane {100 * to_the_wall:+.2f} %, depth {1e6 * depth:.1f} um, "
          f"lowest node {1e6 * shape[:, 2].min():+.1f} um")
    assert to_the_wall == pytest.approx(ROD_TO_THE_WALL[cells][1], abs=1e-3) and 0.0 < to_the_wall < ROD_TO_THE_WALL_TOL
    assert depth == pytest.approx(ROD_DEPTH[cells][1], rel=0.1) and depth > 1.3 * ROD_DEPTH[cells][0]
    assert shape[:, 2].min() < -depth  # nodes inside the rod lie deeper behind the wall than its surface does


def test_the_taylor_bar_with_contact_at_points_and_a_stiffer_contact_is_inside_the_limit_on_the_coarse_mesh():
    """What the miss of the test above comes from: the contact is soft. Four times the penalty, and the same measure is inside."""
    factor, expected, deep = ROD_POINTS_STIFFER
    cells = (2, 20)
    copper = taylor_study(True).materials[0].material
    mesh = quarter_cylinder(ROD_RADIUS, ROD_LENGTH, *cells)
    shortening = {}
    for held in (True, False):
        result = run_explicit_study(mesh, taylor_study(held, None if held else "points", None if held else factor * contact.DEFAULT_PENALTY), {1: copper})
        shape = mesh.nodes + result.steps[-1].node_fields["displacement"]
        shortening[held] = ROD_LENGTH - np.ptp(shape[:, 2])
        assert result.summary["completed"] and {c.name: c.status for c in result.checks}["energy_balance"] == "pass"
    apart = shortening[False] / shortening[True] - 1.0
    depth = result.summary["contact"]["max_penetration"]
    print(f"[measured] Taylor bar {cells}, contact at points, {factor:g} times the penalty: shortening {100 * apart:+.2f} %, depth {1e6 * depth:.1f} um")
    assert abs(apart) < ROD_SHORTENING_TOL and apart == pytest.approx(expected, abs=1.5e-3)
    assert depth == pytest.approx(deep, rel=0.1) and depth < 0.5 * ROD_DEPTH[cells][1]
