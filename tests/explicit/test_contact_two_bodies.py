"""Two elastic balls meet head on: what each contact method gives between two bodies, against Hertz's theory for two bodies.

Two balls of different size and material, not a ball on a block. For a ball on a flat the closed form takes the flat as a half-space
of unlimited mass, which no block is that a test can mesh; for two balls it has every number, and a ball follows the contact as one
mass once the contact outlasts a few wave transits of its diameter. Nothing is the same on the two sides: radius 10 and 15 mm,
modulus 10 and 40 MPa, Poisson's ratio 0.3 and 0.2, density 1000 and 2500 kg/m^3, and meshes that do not match. The softer ball
gives 79 % of the approach. A quarter of each ball is modelled, with frictionless supports on the planes x = 0 and y = 0.

They close at 0.1 m/s: the contact radius is then 0.068 and 0.045 of the two radii and the contact lasts 11.3 and 9.6 wave transits
of the two diameters, inside the limits ``hertz_impact`` flags (0.1 and 5).

What was measured (2026-12-25) on three meshes with 1.3 to 1.5, 2.1 to 2.4 and 2.8 to 3.2 element edges across the contact radius
(``MEASURED``), and once on a finer one that no test runs (20 and 30 cells, 420,000 elements, 3.5 to 4.0 edges):

* The stress zz at the first point of contact at half the contact time, which Hertz gives as minus the peak pressure in both
  bodies. Contact at points: 3.1 and 6.0 % below Hertz in the upper and the lower ball on the coarse mesh, 2.6 and 1.5 % below on
  the medium one, 1.7 % below and 0.1 % above on the fine one (1.2 % below and 0.5 % above on the finer one). Contact at nodes, the
  default: 15.5 % above and 16.4 % below, 10.1 and 0.2 % above, 10.4 and 5.8 % above (10.4 and 8.3 % above on the finer one).
  Refining the mesh does not bring contact at nodes to Hertz: the upper ball stays 10 % too high and the lower one, which has
  the same pressure at that point, climbs after it.
* The two balls have one and the same pressure at that point, so their two readings should be one number. With contact at
  nodes they are 31.9, 10.0 and 4.7 % of the peak pressure apart (2.1 % on the finer mesh); with contact at points 2.9, 1.1 and
  1.8 % (1.8 % on the finer one). The 1.8 % that contact at points keeps does not go away with the mesh; its cause was not found.
* Largest force, contact time and approach are the same with both methods to half a per cent on the two finer meshes, and a
  little off Hertz the same way: 2.4 to 3.1 % more force, 1.7 to 2.1 % less time, 1.2 to 1.7 % less approach. The methods agree,
  the meshes agree, and the distance grows with the contact: at three times the speed, where the contact radius is 0.106 of the
  smaller ball's, the medium mesh is 4.7 and 5.1 % above in force. So this is taken as the limit of the theory, which wants the
  contact small against both bodies, and not as an error of either method. No third solver was run on this pair.
* Sideways (stress xx = yy at the first point) Hertz's half-spaces have (1 + 2 nu) / 2 of the peak pressure: 0.80 and 0.70. Contact
  at points reads 0.76 in the softer ball on the medium, the fine and the finer mesh and 0.74, 0.73 and 0.73 in the stiffer one:
  5 % less and 4 to 6 % more than Hertz, and 8 % less and 6 % more at three times the speed. A miss against Hertz that goes with
  the size of the contact and not with the mesh; held as measured, its cause was not found.
* What one ball gets the other loses, force by force and impulse by impulse, to the last digits of single precision (and to
  round-off in double precision), and the energy balance closes to 1e-7 of the energy they meet with. Contact at points creates
  or loses about ten times less energy in the contact than contact at nodes (6e-6 against 7e-5 of that energy on the coarse mesh).
"""

import functools
import math

import numpy as np
import pytest
from explicit_cases import material
from impact_cases import QUARTER_BALL_FACES, ball_mesh, quarter_ball_mesh
from test_contact_support import body_nodes, face_nodes, merge

from fea.explicit import ContactSetup, ExplicitOptions, lumped_mass, run_explicit
from fea.explicit.contact import SCHEMES, ContactOptions, SurfacePair
from fea.verify.analytic import hertz_impact, hertz_sphere

UPPER, LOWER = material(name="soft", E=10e6, nu=0.3, rho=1000.0), material(name="stiffer", E=40e6, nu=0.2, rho=2500.0)
RADII = (0.010, 0.015)
SPEED = 0.1  # m/s, the speed at which they close
#: Cells across the radius of the upper and the lower ball; the lower ball is half again as large, so the elements at the contact
#: are about as large on both sides. FOCUS makes them a quarter of the even size where the axis leaves a ball.
MESHES = {"coarse": (8, 12), "medium": (12, 18), "fine": (16, 24)}
FOCUS = 0.75
LEVELS = ("coarse", "medium", pytest.param("fine", marks=pytest.mark.slow))
#: Records of the contact force per contact time (the contact time is read to this), and output steps per contact time.
RECORDS, OUTPUTS = 1000, 10

#: Level -> method -> largest force, contact time and largest approach over Hertz's, then stress zz at the first point of contact at
#: half the contact time over minus Hertz's peak pressure, in the upper and in the lower ball.
MEASURED = {
    "coarse": {"points": (1.0283, 0.971, 0.9750, 0.9686, 0.9396), "nodes": (0.9749, 0.992, 0.9859, 1.1550, 0.8364)},
    "medium": {"points": (1.0274, 0.979, 0.9833, 0.9735, 0.9848), "nodes": (1.0308, 0.982, 0.9875, 1.1014, 1.0018)},
    "fine": {"points": (1.0243, 0.980, 0.9839, 0.9829, 1.0010), "nodes": (1.0271, 0.983, 0.9880, 1.1042, 1.0576)},
}
#: Four runs gave the numbers above to the last digit written, and double precision gives them too. The limits are ten times
#: that digit and, for the contact time, which is read to one record of the force (a thousandth), two records and a half.
REPEATS, TIME_REPEATS = 1.0e-3, 2.5e-3
#: What the numbers above may move between single and double precision: measured 1e-6 at most (a stress, coarse mesh, nodes).
PRECISION = 1.0e-5
#: Element edges across the contact radius on the two sides (corner nodes along the surface, counted from the first point).
ACROSS = {"coarse": (1.31, 1.55), "medium": (2.07, 2.38), "fine": (2.75, 3.21)}
#: Stress xx = yy at the first point of contact over minus Hertz's peak pressure, with contact at points, upper and lower ball.
#: Hertz's half-spaces have (1 + 2 nu) / 2: 0.80 and 0.70.
LATERAL = {"medium": (0.7623, 0.7395), "fine": (0.7613, 0.7306)}
#: Three times the speed on the medium mesh: largest force, contact time and approach over Hertz's, by method; and the stress
#: xx = yy at the first point with contact at points, as in LATERAL.
FASTER = {"points": (1.0474, 0.967, 0.9699), "nodes": (1.0506, 0.972, 0.9762)}
FASTER_LATERAL = (0.7355, 0.7449)


def hertz(speed: float = SPEED):
    return hertz_impact(speed, RADII[0], UPPER.youngs_modulus, UPPER.poisson_ratio, UPPER.density, radius_2=RADII[1],
                        modulus_2=LOWER.youngs_modulus, poisson_2=LOWER.poisson_ratio, density_2=LOWER.density)


def two_balls(level: str):
    """The upper ball on the lower one, touching at the origin: bodies 1 and 2, the faces of the second after those of the first."""
    upper, lower = MESHES[level]
    return merge([quarter_ball_mesh(RADII[0], upper, centre=(0.0, 0.0, RADII[0]), focus=FOCUS),
                  quarter_ball_mesh(RADII[1], lower, centre=(0.0, 0.0, -RADII[1]), focus=FOCUS)])


@functools.cache
def meet(level: str, scheme: str, speed: float = SPEED, dtype: str = "float32") -> dict:
    """One run: the balls close at ``speed`` along z with no momentum between them. Forces and impulses are those of the whole
    balls (four times the quarter model's); the fields of the run are let go of, a fine mesh holds half a gigabyte of them."""
    ref = hertz(speed)
    contact_time, radius, pressure = ref["contact_time"], ref["peak_contact_radius"], ref["peak_pressure"]
    mesh = two_balls(level)
    materials = {1: UPPER, 2: LOWER}
    mass = lumped_mass(mesh, materials)
    bodies = [body_nodes(mesh, 1), body_nodes(mesh, 2)]
    m1, m2 = (mass[nodes].sum() for nodes in bodies)
    start = np.zeros((mesh.n_nodes, 3))
    start[bodies[0], 2], start[bodies[1], 2] = -speed * m2 / (m1 + m2), speed * m1 / (m1 + m2)
    sphere, x0, y0 = (QUARTER_BALL_FACES[name] for name in ("sphere", "x0", "y0"))
    shift = len(QUARTER_BALL_FACES)  # the faces of the lower ball
    held = np.concatenate([3 * np.union1d(face_nodes(mesh, x0), face_nodes(mesh, x0 + shift)),
                           3 * np.union1d(face_nodes(mesh, y0), face_nodes(mesh, y0 + shift)) + 1])
    setup = ContactSetup(pairs=(SurfacePair([sphere], [sphere + shift]),), options=ContactOptions(scheme=scheme))
    result = run_explicit(mesh, materials, duration=1.25 * contact_time, initial_velocity=start, fixed_dofs=held,
                          output_interval=contact_time / OUTPUTS, dtype=dtype, options=ExplicitOptions(energy_interval=contact_time / RECORDS),
                          contact=setup)
    seen, energy = result.contact, result.energy
    time, force = seen["time"], seen["pair_force"][:, 0, 2]  # of the lower ball on the upper one
    touching = time[force > 1e-4 * force.max()]
    steps = result.steps
    half = steps[OUTPUTS // 2]
    assert half.value == pytest.approx(0.5 * contact_time, rel=1e-9)
    poles = [nodes[np.argmin(np.linalg.norm(mesh.nodes[nodes], axis=1))] for nodes in bodies]
    assert np.abs(mesh.nodes[poles]).max() == 0.0  # the first point of contact is a node of each ball
    stress = half.node_fields["stress"][poles] / -pressure
    corners, across = np.unique(mesh.tets[:, :4]), []
    for face in (sphere, sphere + shift):  # corner nodes of each surface along the plane y = 0, out from the first point
        skin = np.intersect1d(face_nodes(mesh, face), corners)
        along = np.sort(mesh.nodes[skin[(mesh.nodes[skin, 1] == 0.0) & (np.linalg.norm(mesh.nodes[skin], axis=1) < 3.0 * radius)], 0])
        across.append(float(np.interp(radius, along, np.arange(along.size))))
    centre = np.array([[mass[nodes] @ step.node_fields["displacement"][nodes, 2] / mass[nodes].sum() for nodes in bodies] for step in steps])
    felt = np.array([[mass[nodes] @ step.node_fields["acceleration"][nodes, 2] for nodes in bodies] for step in steps])
    pushing = np.interp([step.value for step in steps], time, force)  # the outputs are records too
    gained = [mass[nodes] @ (steps[-1].node_fields["velocity"][nodes, 2] - start[nodes, 2]) for nodes in bodies]
    given = seen["pair_impulse"][-1, 0, 2]
    parting = gained[0] / m1 - gained[1] / m2 - speed  # the speed at which the centres of mass part
    return {
        "force": 4.0 * force.max() / ref["peak_force"], "time": (touching[-1] - touching[0]) / contact_time,
        "approach": (centre[:, 1] - centre[:, 0]).max() / ref["peak_approach"],
        "stress": tuple(stress[:, 2]), "lateral": tuple(0.5 * (stress[:, 0] + stress[:, 1])), "across": tuple(across),
        "impulse": 4.0 * given / ref["impulse"], "summed_every_step": bool(seen["impulse_every_step"]),
        "gained": (gained[0] / given, gained[1] / given),
        "felt": (np.abs(felt[:, 0] - pushing).max() / force.max(), np.abs(felt[:, 1] + pushing).max() / force.max()),
        "restitution": parting / speed, "balance": energy["balance_error"].max(),
        "contact_energy": np.abs(energy["contact_energy_error"]).max() / energy["kinetic"][0],
        "in_the_penalty": energy["contact_penalty"].max() / energy["kinetic"][0], "friction": energy["contact_friction"].max(),
        "depth": seen["max_penetration"].max() / ref["peak_approach"], "active": int(seen["active"].max()),
        "touching_at_the_end": int(seen["active"][-1]), "released": int(seen["released"].max()), "missed": int(np.sum(seen["missed"])),
        "scheme": seen["report"].scheme,
    }


# ------------------------------------------------------------------------------------------------ the reference
def test_the_reference_is_hertz_for_two_bodies():
    """``hertz_impact`` with two elastic balls, against things that do not come from it. Checked 2026-12-25.

    The static law as printed (en.wikipedia.org/wiki/Contact_mechanics, sphere on a half-space and two spheres; the sphere formulas
    of amesweb.info/HertzianContact/HertzianContactCalculationSteps.aspx, which names Shigley's Mechanical Engineering Design):
    1/E* = (1 - nu1^2)/E1 + (1 - nu2^2)/E2, 1/R = 1/R1 + 1/R2, a^3 = 3 F R / (4 E*), d = a^2 / R, p0 = 3 F / (2 pi a^2).
    The two surfaces under that pressure, by integration of the point load on a half-space (1 - nu^2) P / (pi E r): they must fit,
    u1 + u2 = d - r^2 / (2 R1) - r^2 / (2 R2), which is what makes E* and R. And the impact as two masses on that spring, each
    integrated by itself: nothing of the reduced mass or of the contact time is put in.
    """
    from scipy.integrate import dblquad, solve_ivp

    ref = hertz()
    assert not ref.notes and ref["contact_to_radius"] < 0.07  # small enough and slow enough by the function's own limits
    transits = [ref["contact_time"] * math.sqrt(m.youngs_modulus / m.density) / (2.0 * r) for m, r in zip((UPPER, LOWER), RADII, strict=True)]
    assert transits[0] == pytest.approx(ref["wave_transits"]) and min(transits) > 9.5  # 11.3 and 9.6
    compliance = [(1.0 - m.poisson_ratio**2) / m.youngs_modulus for m in (UPPER, LOWER)]
    modulus, radius = 1.0 / sum(compliance), 1.0 / (1.0 / RADII[0] + 1.0 / RADII[1])
    force, a, p0, d = (ref[key] for key in ("peak_force", "peak_contact_radius", "peak_pressure", "peak_approach"))
    assert a == pytest.approx((0.75 * force * radius / modulus) ** (1.0 / 3.0), rel=1e-12)
    assert d == pytest.approx(a * a / radius, rel=1e-12) and p0 == pytest.approx(1.5 * force / (math.pi * a * a), rel=1e-12)
    static = hertz_sphere(force, RADII[0], UPPER.youngs_modulus, UPPER.poisson_ratio, radius_2=RADII[1], modulus_2=LOWER.youngs_modulus,
                          poisson_2=LOWER.poisson_ratio)
    assert (static["contact_radius"], static["peak_pressure"]) == pytest.approx((a, p0), rel=1e-12)

    def sink(r, share):
        """Normal displacement at radius r of a half-space under Hertz's pressure, in polar coordinates about that point."""
        def pressure(rho, phi):
            return p0 * math.sqrt(max(1.0 - (r * r + rho * rho + 2.0 * r * rho * math.cos(phi)) / (a * a), 0.0))

        def reach(phi):
            return -r * math.cos(phi) + math.sqrt(max(a * a - (r * math.sin(phi)) ** 2, 0.0))

        return share / math.pi * dblquad(pressure, 0.0, 2.0 * math.pi, 0.0, reach, epsabs=1e-9 * p0 * a, epsrel=1e-9)[0]

    for part in (0.0, 0.5, 0.9):  # the two surfaces sink by their shares of one integral
        r = part * a
        # measured 2e-16 apart; the limit is ten times what the integral is asked for
        assert sink(r, sum(compliance)) == pytest.approx(d - r * r / (2.0 * RADII[0]) - r * r / (2.0 * RADII[1]), rel=1e-8)
    assert compliance[0] / sum(compliance) == pytest.approx(0.7913, abs=1e-4)  # the softer ball gives 79 % of the approach

    m1, m2 = (4.0 / 3.0 * math.pi * m.density * r**3 for m, r in zip((UPPER, LOWER), RADII, strict=True))
    stiffness = 4.0 / 3.0 * modulus * math.sqrt(radius)

    def motion(t, y):  # heights and speeds of the two centres; they overlap by y[1] - y[0]
        push = stiffness * max(y[1] - y[0], 0.0) ** 1.5
        return [y[2], y[3], push / m1, -push / m2]

    def apart(t, y):
        return y[1] - y[0] if t > 0.1 * ref["contact_time"] else 1.0

    apart.terminal, apart.direction = True, -1
    v1, v2 = -SPEED * m2 / (m1 + m2), SPEED * m1 / (m1 + m2)
    path = solve_ivp(motion, (0.0, 2.0 * ref["contact_time"]), [0.0, 0.0, v1, v2], events=apart, rtol=1e-10, atol=1e-16,
                     max_step=ref["contact_time"] / 500, dense_output=True)
    # measured: contact time 2e-10 off, approach 8e-10, force 1.3e-9, speeds 1.9e-9, impulse 1e-9 (the integration is asked for 1e-10)
    assert path.t[-1] == pytest.approx(ref["contact_time"], rel=2e-8)
    overlap = np.diff(path.sol(np.linspace(0.0, path.t[-1], 20001))[:2], axis=0)[0]
    assert overlap.max() == pytest.approx(d, rel=2e-8) and stiffness * overlap.max() ** 1.5 == pytest.approx(force, rel=2e-8)
    assert path.y[2:, -1] == pytest.approx([-v1, -v2], rel=2e-8)  # each leaves with the speed it came with, turned round
    assert m1 * (path.y[2, -1] - v1) == pytest.approx(ref["impulse"], rel=2e-8)


@pytest.mark.parametrize(("divisions", "focus"), [(4, 0.0), (6, FOCUS)])
def test_a_quarter_ball_is_the_cut_of_the_whole_ball_between_two_flat_planes(divisions, focus):
    radius, centre = RADII[0], (0.0, 0.0, RADII[0])
    quarter, whole = (make(radius, divisions, centre=centre, focus=focus) for make in (quarter_ball_mesh, ball_mesh))
    middle = whole.nodes[whole.tets[:, :4]].mean(axis=1)
    cut = np.unique(whole.tets[(middle[:, 0] > 0.0) & (middle[:, 1] > 0.0)])
    ours, theirs = (np.unique(np.round(nodes * 1e12).astype(np.int64), axis=0) for nodes in (quarter.nodes, whole.nodes[cut]))
    assert np.array_equal(ours, theirs) and 4 * quarter.n_tets == whole.n_tets
    sphere, x0, y0 = (face_nodes(quarter, QUARTER_BALL_FACES[name]) for name in ("sphere", "x0", "y0"))
    assert np.all(quarter.nodes[x0, 0] == 0.0) and np.all(quarter.nodes[y0, 1] == 0.0)  # flat to the last bit
    assert (quarter.nodes[:, 0] == 0.0).sum() == x0.size and (quarter.nodes[:, 1] == 0.0).sum() == y0.size
    assert quarter.nodes[:, 0].min() == 0.0 and quarter.nodes[:, 1].min() == 0.0
    assert np.linalg.norm(quarter.nodes[sphere] - centre, axis=1) == pytest.approx(radius, rel=1e-12)
    masses = [lumped_mass(mesh, {1: UPPER}).sum() for mesh in (quarter, whole)]
    assert 4.0 * masses[0] == pytest.approx(masses[1], rel=1e-12)
    with pytest.raises(ValueError, match="centre must lie on it"):
        quarter_ball_mesh(radius, divisions, centre=(1.0e-3, 0.0, 0.0))


# ------------------------------------------------------------------------------------- the balls against Hertz
@pytest.mark.gpu
@pytest.mark.parametrize("scheme", SCHEMES)
@pytest.mark.parametrize("level", LEVELS)
def test_two_balls_against_hertz_in_force_time_approach_and_stress_at_the_first_point(level, scheme):
    got = meet(level, scheme)
    found = (got["force"], got["time"], got["approach"], *got["stress"])
    print(f"[measured] two balls, {level}, {scheme}: force {found[0]:.4f}, contact time {found[1]:.3f}, approach {found[2]:.4f} of Hertz; "
          f"stress zz at the first point {found[3]:.4f} (upper) and {found[4]:.4f} (lower) of the peak pressure; "
          f"{got['across'][0]:.2f} and {got['across'][1]:.2f} element edges across the contact radius")
    assert got["scheme"] == scheme and got["across"] == pytest.approx(ACROSS[level], abs=0.01)
    held = MEASURED[level][scheme]
    assert found[1] == pytest.approx(held[1], abs=TIME_REPEATS)
    assert (found[0], *found[2:]) == pytest.approx((held[0], *held[2:]), abs=REPEATS)
    assert got["released"] == 0 and got["missed"] == 0 and got["touching_at_the_end"] == 0 and got["active"] > 10
    assert got["depth"] < 0.05  # the surfaces overlap by 4.4 % of the approach at most (nodes, coarse), 1.6 % with points on the fine mesh


@pytest.mark.gpu
@pytest.mark.parametrize("level", LEVELS)
def test_contact_at_points_comes_to_the_stress_of_hertz_in_both_bodies_and_contact_at_nodes_does_not(level):
    """The statement of the two methods between two bodies, on the numbers held above.

    The two bodies have one and the same pressure at the first point of contact, so their two readings should agree with each
    other as well as with Hertz. With contact at points both hold to 3 % and to 2 % once two element edges span the contact
    radius. With contact at nodes the upper ball is 10 % or more above Hertz on every mesh."""
    at_points, at_nodes = (np.array(meet(level, scheme)["stress"]) for scheme in ("points", "nodes"))
    off = {"points": np.abs(at_points - 1.0).max(), "nodes": np.abs(at_nodes - 1.0).max()}
    apart = {"points": abs(at_points[0] - at_points[1]), "nodes": abs(at_nodes[0] - at_nodes[1])}
    print(f"[measured] two balls, {level}: furthest from Hertz {100 * off['points']:.1f} % (points) and {100 * off['nodes']:.1f} % (nodes); "
          f"the two bodies apart by {100 * apart['points']:.1f} % (points) and {100 * apart['nodes']:.1f} % (nodes)")
    assert at_nodes[0] > 1.08 and off["nodes"] > 2.5 * off["points"]  # nodes 16.4, 10.1, 10.4 % off; points 6.0, 2.6, 1.7 %
    assert apart["nodes"] > 2.0 * apart["points"]  # nodes 31.9, 10.0, 4.7 % apart; points 2.9, 1.1, 1.8 %
    if level == "coarse":  # 1.3 and 1.5 element edges across the contact radius: too few for either method
        assert 0.05 < off["points"] < 0.07  # measured 6.0 %
        return
    assert off["points"] < 0.03 and apart["points"] < 0.02  # measured 2.6 and 1.7 % off, 1.1 and 1.8 % apart
    # sideways Hertz's half-spaces have (1 + 2 nu) / 2 of the pressure, 0.80 and 0.70: the balls read 5 % less and 4 to 6 % more
    lateral = meet(level, "points")["lateral"]
    assert lateral == pytest.approx(LATERAL[level], abs=REPEATS)
    assert 0.94 < lateral[0] / 0.80 < 0.96 and 1.03 < lateral[1] / 0.70 < 1.07


@pytest.mark.gpu
@pytest.mark.parametrize("level", ["medium", pytest.param("fine", marks=pytest.mark.slow)])
def test_force_time_and_approach_do_not_depend_on_the_method_and_are_a_little_off_hertz(level):
    points, nodes = (np.array([meet(level, scheme)[key] for key in ("force", "time", "approach")]) for scheme in ("points", "nodes"))
    assert np.abs(points / nodes - 1.0).max() < 6e-3  # measured 0.34 % (force), 0.3 % (time), 0.43 % (approach) at most
    for got in (points, nodes):  # stiffer than Hertz: 2.4 to 3.1 % more force, 1.7 to 2.1 % less time, 1.2 to 1.7 % less approach
        assert 1.02 < got[0] < 1.035 and 0.975 < got[1] < 0.985 and 0.98 < got[2] < 0.99


@pytest.mark.gpu
@pytest.mark.slow
def test_at_three_times_the_speed_both_methods_are_further_off_hertz_alike():
    """Why force, time and approach are 2 to 3 % off Hertz above: the balls are not the half-spaces of the theory. At three times
    the speed the contact radius is 0.106 of the smaller ball's in place of 0.068, and both methods move away from Hertz together."""
    ref = hertz(3.0 * SPEED)
    assert ref["contact_to_radius"] == pytest.approx(0.1055, abs=1e-4) and len(ref.notes) == 1  # the function says so itself
    for scheme in SCHEMES:
        got = meet("medium", scheme, 3.0 * SPEED)
        found = (got["force"], got["time"], got["approach"])
        print(f"[measured] two balls at three times the speed, medium, {scheme}: force {found[0]:.4f}, contact time {found[1]:.3f}, approach {found[2]:.4f} of Hertz")
        assert found[1] == pytest.approx(FASTER[scheme][1], abs=TIME_REPEATS)
        assert (found[0], found[2]) == pytest.approx((FASTER[scheme][0], FASTER[scheme][2]), abs=REPEATS)
        slow = meet("medium", scheme)
        # 1.7 and 1.6 times as far above in force, 1.8 and 1.9 times as far below in approach; the contact radius is 1.55 times as large
        assert found[0] - 1.0 > 1.4 * (slow["force"] - 1.0) and 1.0 - found[2] > 1.4 * (1.0 - slow["approach"])
    lateral, slower = meet("medium", "points", 3.0 * SPEED)["lateral"], meet("medium", "points")["lateral"]
    assert lateral == pytest.approx(FASTER_LATERAL, abs=REPEATS)  # 8 % below and 6 % above Hertz's 0.80 and 0.70
    assert lateral[0] < slower[0] < 0.80 and lateral[1] > slower[1] > 0.70


# ------------------------------------------------------------------------------- equal and opposite, and the energy
@pytest.mark.gpu
@pytest.mark.parametrize("scheme", SCHEMES)
@pytest.mark.parametrize("level", LEVELS)
def test_what_one_ball_gets_the_other_loses_and_the_energy_is_accounted_for(level, scheme):
    got = meet(level, scheme)
    print(f"[measured] two balls, {level}, {scheme}: momentum gained over the impulse of the pair {got['gained'][0] - 1.0:+.1e} and {got['gained'][1] + 1.0:+.1e} from "
          f"+1 and -1; mass times acceleration against the pair force {got['felt'][0]:.1e} and {got['felt'][1]:.1e} of the peak; balance {got['balance']:.1e}; "
          f"contact energy error {got['contact_energy']:.1e}; in the penalty {got['in_the_penalty']:.3f}; depth {got['depth']:.3f}; "
          f"impulse {got['impulse'] - 1.0:+.1e} from 1; restitution {got['restitution']:.5f}")
    # the impulse: what the contact says it gave the upper ball is what that ball has gained, and what the lower one has lost
    assert got["summed_every_step"]
    assert got["gained"][0] == pytest.approx(1.0, abs=3e-7) and got["gained"][1] == pytest.approx(-1.0, abs=3e-7)  # measured 3e-8 at most
    assert got["impulse"] == pytest.approx(1.0, abs=2e-4)  # 2 m v of the reduced mass: measured 3e-5 to 7e-5 short, as the restitution is
    # the force, at every output: each ball's mass times its acceleration along z is the pair force, with one sign and the other
    assert max(got["felt"]) < 5e-7  # measured 8e-8 of the largest force at most: single precision (see the next test)
    # the energy: the plain balance of the run, and what the contact created or lost, as the ball on a wall is held to
    assert got["balance"] < 5e-7  # measured 6e-8 at most
    assert got["contact_energy"] < 1e-4  # measured 2e-6 to 6e-6 with points, 2e-5 to 7.5e-5 with nodes: the limit of test_impact_wall.py
    assert got["friction"] == 0.0 and got["in_the_penalty"] < 0.05  # the energy is in the balls, not in the penalty springs: 4.1 % at most
    assert got["restitution"] == pytest.approx(1.0, abs=5e-4)  # measured 0.99987 to 0.99994: next to nothing stays behind as vibration


@pytest.mark.gpu
@pytest.mark.slow
@pytest.mark.parametrize("scheme", SCHEMES)
def test_in_double_precision_the_two_balls_push_each_other_to_round_off(scheme):
    """The few 1e-8 of the test above are the arithmetic of single precision, not the methods: both give every force they put on
    one body to the other with the opposite sign."""
    got, single = meet("coarse", scheme, SPEED, "float64"), meet("coarse", scheme)
    print(f"[measured] two balls in double precision, coarse, {scheme}: mass times acceleration against the pair force {got['felt'][0]:.1e} and "
          f"{got['felt'][1]:.1e} of the peak; momentum gained by the two together {got['gained'][0] + got['gained'][1]:+.1e} of the impulse; each against "
          f"the impulse of the pair {got['gained'][0] - 1.0:+.1e}; balance {got['balance']:.1e}")
    # measured 2e-16 and 3e-16, a unit in the last place of sums over 40,000 nodes; a hundred of them are let through
    assert max(got["felt"]) < 2e-14 and abs(got["gained"][0] + got["gained"][1]) < 2e-14
    assert got["gained"][0] == pytest.approx(1.0, abs=5e-9)  # the impulse the contact sums step by step: measured 1e-10 and 4e-10 off
    # and the numbers held above do not depend on the precision
    moved = [abs(got[key] - single[key]) for key in ("force", "time", "approach")] + list(np.abs(np.subtract(got["stress"], single["stress"])))
    print(f"[measured] two balls, coarse, {scheme}: double against single precision, force, time, approach and the two stresses over "
          f"Hertz's move by " + ", ".join(f"{value:.1e}" for value in moved))
    assert max(moved) < PRECISION
