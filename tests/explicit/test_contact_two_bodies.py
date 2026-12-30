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
from fea.explicit.contact import DEFAULT_PENALTY, SCHEMES, ContactOptions, SurfacePair
from fea.verify.analytic import hertz_impact, hertz_sphere

SOFT, STIFF = material(name="soft", E=10e6, nu=0.3, rho=1000.0), material(name="stiffer", E=40e6, nu=0.2, rho=2500.0)
#: The pairs, the upper ball first: the two materials and the two radii [m]. The unlike pair is the subject; the two like pairs,
#: where the two balls differ in nothing but the mesh, tell what goes with the meshes from what goes with the materials.
PAIRS = {"unlike": ((SOFT, STIFF), (0.010, 0.015)), "soft": ((SOFT, SOFT), (0.010, 0.010)), "stiff": ((STIFF, STIFF), (0.015, 0.015))}
SPEED = 0.1  # m/s, the speed at which the unlike balls close; the like pairs close so that Hertz gives them the same contact radius
#: Case -> pair, and cells across the radius of the upper and of the lower ball. FOCUS makes the cells a quarter of the even size
#: where the axis leaves a ball. Coarse, medium and fine keep 2 cells to 3, which puts the first corner node of the upper ball a
#: little further from the first point of contact than that of the lower one (``MESH``); the two cases named by their cells put
#: it nearer, and the two balls of a like pair differ in nothing but the cells.
CASES = {
    "coarse": ("unlike", (8, 12)), "medium": ("unlike", (12, 18)), "fine": ("unlike", (16, 24)),
    "cells_16_18": ("unlike", (16, 18)), "cells_14_18": ("unlike", (14, 18)),
    "two_soft": ("soft", (12, 13)), "two_stiff": ("stiff", (17, 18)),
}
FOCUS = 0.75
_slow = pytest.mark.slow
#: Every case, and those with two element edges or more across the contact radius on both sides: all but the coarse one.
EVERY = ("coarse", "medium", "cells_16_18", *(pytest.param(case, marks=_slow) for case in ("fine", "cells_14_18", "two_soft", "two_stiff")))
RESOLVED = EVERY[1:]
#: Records of the contact force per contact time (the contact time is read to this), and output steps per contact time.
RECORDS, OUTPUTS = 1000, 10

#: Case -> method -> the run as ``numbers`` gives it. Largest force, contact time and largest approach over those of Hertz's
#: impact. Then "pressing": the pressure Hertz's static law gives at the first point for the force the run has at half the
#: contact time, over the peak pressure of Hertz's impact. Then stress zz at the first point at that time over minus that
#: static pressure, in the upper and in the lower ball, and stress xx = yy there in the same way.
MEASURED = {
    TABLE
}
#: Case -> where the first corner node of each surface lies, counted from the first point of contact, over Hertz's largest
#: contact radius; and the element edges across that radius (corner nodes along the surface). The upper ball, then the lower one.
MESH = {
    TABLE
}
#: The medium case at three times the speed, at four times the default penalty, and the coarse case with whole balls and no
#: supports in place of the quarter model: rows as in ``MEASURED``.
FASTER = {
    TABLE
}
STIFFER = {
    TABLE
}
WHOLE = {
    TABLE
}
#: Each number above was given to the last digit written by two runs of this file's ``meet`` or more (2026-12-26 and
#: 2026-12-29), and those of the coarse, medium and fine cases by the runs of 2026-12-25 too; double precision gives them as
#: well. The limits are ten times that digit and, for the contact time, which is read to one record of the force (a
#: thousandth), two records and a half.
REPEATS, TIME_REPEATS = 1.0e-3, 2.5e-3
#: What the numbers above may move between single and double precision: measured 1e-6 at most (a stress, coarse mesh, nodes).
PRECISION = 1.0e-5


def hertz(pair: str = "unlike", speed: float | None = None):
    (upper, lower), radii = PAIRS[pair]
    return hertz_impact(closing_speed(pair) if speed is None else speed, radii[0], upper.youngs_modulus, upper.poisson_ratio, upper.density,
                        radius_2=radii[1], modulus_2=lower.youngs_modulus, poisson_2=lower.poisson_ratio, density_2=lower.density)


@functools.cache
def closing_speed(pair: str) -> float:
    """The unlike balls close at ``SPEED``; another pair at the speed at which Hertz's impact has the same largest contact radius."""
    if pair == "unlike":
        return SPEED
    from scipy.optimize import brentq

    target = hertz("unlike")["peak_contact_radius"]
    return brentq(lambda speed: hertz(pair, speed)["peak_contact_radius"] - target, 0.01, 1.0, xtol=1e-15, rtol=1e-14)


def two_balls(case: str, whole: bool = False):
    """The upper ball on the lower one, touching at the origin: bodies 1 and 2, the faces of the second after those of the first."""
    pair, cells = CASES[case]
    radii, make = PAIRS[pair][1], ball_mesh if whole else quarter_ball_mesh
    return merge([make(radii[0], cells[0], centre=(0.0, 0.0, radii[0]), focus=FOCUS),
                  make(radii[1], cells[1], centre=(0.0, 0.0, -radii[1]), focus=FOCUS)])


@functools.cache
def meet(case: str, scheme: str, faster: float = 1.0, dtype: str = "float32", stiffer: float = 1.0, whole: bool = False) -> dict:
    """One run: the balls of ``case`` close along z with no momentum between them, ``faster`` times as fast as ``closing_speed``
    says, with ``stiffer`` times the default penalty. A quarter of each ball with frictionless supports on the planes x = 0 and
    y = 0, or the whole balls with no support at all.

    Forces and impulses are those of the whole balls. The stresses are those at the first point of contact at half the contact
    time, over minus the pressure that Hertz's static law gives there for the force the run has at that moment; ``pressing`` is
    that pressure over the peak pressure of Hertz's impact, so a stress times ``pressing`` is the stress over the latter. The
    fields of the run are let go of, a fine mesh holds half a gigabyte of them."""
    pair = CASES[case][0]
    (upper, lower), radii = PAIRS[pair]
    speed = faster * closing_speed(pair)
    ref = hertz(pair, speed)
    contact_time, radius, pressure = ref["contact_time"], ref["peak_contact_radius"], ref["peak_pressure"]
    mesh = two_balls(case, whole)
    materials = {1: upper, 2: lower}
    mass = lumped_mass(mesh, materials)
    bodies = [body_nodes(mesh, 1), body_nodes(mesh, 2)]
    m1, m2 = (mass[nodes].sum() for nodes in bodies)
    start = np.zeros((mesh.n_nodes, 3))
    start[bodies[0], 2], start[bodies[1], 2] = -speed * m2 / (m1 + m2), speed * m1 / (m1 + m2)
    if whole:
        spheres, held, parts = (1, 2), None, 1.0
    else:
        sphere, x0, y0 = (QUARTER_BALL_FACES[name] for name in ("sphere", "x0", "y0"))
        shift = len(QUARTER_BALL_FACES)  # the faces of the lower ball
        spheres, parts = (sphere, sphere + shift), 4.0
        held = np.concatenate([3 * np.union1d(face_nodes(mesh, x0), face_nodes(mesh, x0 + shift)),
                               3 * np.union1d(face_nodes(mesh, y0), face_nodes(mesh, y0 + shift)) + 1])
    options = ContactOptions(scheme=scheme) if stiffer == 1.0 else ContactOptions(scheme=scheme, penalty=stiffer * DEFAULT_PENALTY)
    setup = ContactSetup(pairs=(SurfacePair([spheres[0]], [spheres[1]]),), options=options)
    result = run_explicit(mesh, materials, duration=1.25 * contact_time, initial_velocity=start, fixed_dofs=held,
                          output_interval=contact_time / OUTPUTS, dtype=dtype, options=ExplicitOptions(energy_interval=contact_time / RECORDS),
                          contact=setup)
    seen, energy = result.contact, result.energy
    time, force = seen["time"], seen["pair_force"][:, 0, 2]  # of the lower ball on the upper one, in the model
    touching = time[force > 1e-4 * force.max()]
    steps = result.steps
    half = steps[OUTPUTS // 2]
    assert half.value == pytest.approx(0.5 * contact_time, rel=1e-9)
    pushing = np.interp([step.value for step in steps], time, force)  # the outputs are records too
    static = hertz_sphere(parts * pushing[OUTPUTS // 2], radii[0], upper.youngs_modulus, upper.poisson_ratio, radius_2=radii[1],
                          modulus_2=lower.youngs_modulus, poisson_2=lower.poisson_ratio)["peak_pressure"]
    poles = [nodes[np.argmin(np.linalg.norm(mesh.nodes[nodes], axis=1))] for nodes in bodies]
    assert np.abs(mesh.nodes[poles]).max() == 0.0  # the first point of contact is a node of each ball
    stress = half.node_fields["stress"][poles] / -static
    corners, across, first = np.unique(mesh.tets[:, :4]), [], []
    for face in spheres:  # corner nodes of each surface along the plane y = 0 where x >= 0, out from the first point
        skin = np.intersect1d(face_nodes(mesh, face), corners)
        near = skin[(mesh.nodes[skin, 1] == 0.0) & (mesh.nodes[skin, 0] >= 0.0) & (np.linalg.norm(mesh.nodes[skin], axis=1) < 3.0 * radius)]
        along = np.sort(mesh.nodes[near, 0])
        across.append(float(np.interp(radius, along, np.arange(along.size))))
        first.append(float(along[1] / radius))
    centre = np.array([[mass[nodes] @ step.node_fields["displacement"][nodes, 2] / mass[nodes].sum() for nodes in bodies] for step in steps])
    felt = np.array([[mass[nodes] @ step.node_fields["acceleration"][nodes, 2] for nodes in bodies] for step in steps])
    gained = [mass[nodes] @ (steps[-1].node_fields["velocity"][nodes, 2] - start[nodes, 2]) for nodes in bodies]
    given = seen["pair_impulse"][-1, 0, 2]
    parting = gained[0] / m1 - gained[1] / m2 - speed  # the speed at which the centres of mass part
    return {
        "force": parts * force.max() / ref["peak_force"], "time": (touching[-1] - touching[0]) / contact_time,
        "approach": (centre[:, 1] - centre[:, 0]).max() / ref["peak_approach"], "pressing": static / pressure,
        "zz": tuple(stress[:, 2]), "sideways": tuple(0.5 * (stress[:, 0] + stress[:, 1])), "across": tuple(across), "first": tuple(first),
        "impulse": parts * given / ref["impulse"], "summed_every_step": bool(seen["impulse_every_step"]),
        "gained": (gained[0] / given, gained[1] / given),
        "felt": (np.abs(felt[:, 0] - pushing).max() / force.max(), np.abs(felt[:, 1] + pushing).max() / force.max()),
        "restitution": parting / speed, "balance": energy["balance_error"].max(),
        "contact_energy": np.abs(energy["contact_energy_error"]).max() / energy["kinetic"][0],
        "in_the_penalty": energy["contact_penalty"].max() / energy["kinetic"][0], "friction": energy["contact_friction"].max(),
        "depth": seen["max_penetration"].max() / ref["peak_approach"], "active": int(seen["active"].max()),
        "touching_at_the_end": int(seen["active"][-1]), "released": int(seen["released"].max()), "missed": int(np.sum(seen["missed"])),
        "scheme": seen["report"].scheme,
    }


def numbers(got: dict) -> tuple:
    """A run as the row ``MEASURED`` holds of it."""
    return (got["force"], got["time"], got["approach"], got["pressing"], *got["zz"], *got["sideways"])


# ------------------------------------------------------------------------------------------------ the reference
@pytest.mark.parametrize("pair", PAIRS)
def test_the_reference_is_hertz_for_two_bodies(pair):
    """``hertz_impact`` with two elastic balls, against things that do not come from it. Checked 2026-12-25 for the unlike pair
    and 2026-12-26 for the others.

    The static law as printed (en.wikipedia.org/wiki/Contact_mechanics, sphere on a half-space and two spheres; the sphere formulas
    of amesweb.info/HertzianContact/HertzianContactCalculationSteps.aspx, which names Shigley's Mechanical Engineering Design):
    1/E* = (1 - nu1^2)/E1 + (1 - nu2^2)/E2, 1/R = 1/R1 + 1/R2, a^3 = 3 F R / (4 E*), d = a^2 / R, p0 = 3 F / (2 pi a^2).
    The two surfaces under that pressure, by integration of the point load on a half-space (1 - nu^2) P / (pi E r): they must fit,
    u1 + u2 = d - r^2 / (2 R1) - r^2 / (2 R2), which is what makes E* and R. And the impact as two masses on that spring, each
    integrated by itself: nothing of the reduced mass or of the contact time is put in.
    """
    from scipy.integrate import dblquad, solve_ivp

    (upper, lower), radii = PAIRS[pair]
    speed, ref = closing_speed(pair), hertz(pair)
    assert not ref.notes and ref["contact_to_radius"] < 0.07  # small enough and slow enough by the function's own limits
    transits = [ref["contact_time"] * math.sqrt(m.youngs_modulus / m.density) / (2.0 * r) for m, r in zip((upper, lower), radii, strict=True)]
    # wave transits of the two diameters in the contact time; the function asks for 5
    assert transits[0] == pytest.approx(ref["wave_transits"])
    assert transits == pytest.approx({"unlike": (11.34, 9.56), "soft": (10.67, 10.67), "stiff": (13.42, 13.42)}[pair], abs=0.01)
    compliance = [(1.0 - m.poisson_ratio**2) / m.youngs_modulus for m in (upper, lower)]
    modulus, radius = 1.0 / sum(compliance), 1.0 / (1.0 / radii[0] + 1.0 / radii[1])
    force, a, p0, d = (ref[key] for key in ("peak_force", "peak_contact_radius", "peak_pressure", "peak_approach"))
    assert a == pytest.approx(hertz("unlike")["peak_contact_radius"], rel=1e-12)  # one contact radius for every pair
    assert a == pytest.approx((0.75 * force * radius / modulus) ** (1.0 / 3.0), rel=1e-12)
    assert d == pytest.approx(a * a / radius, rel=1e-12) and p0 == pytest.approx(1.5 * force / (math.pi * a * a), rel=1e-12)
    static = hertz_sphere(force, radii[0], upper.youngs_modulus, upper.poisson_ratio, radius_2=radii[1], modulus_2=lower.youngs_modulus,
                          poisson_2=lower.poisson_ratio)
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
        assert sink(r, sum(compliance)) == pytest.approx(d - r * r / (2.0 * radii[0]) - r * r / (2.0 * radii[1]), rel=1e-8)
    # In the unlike pair the softer ball gives 79 % of the approach. The upper surface, r^2 / (2 R1) high before the balls meet,
    # sinks by its share of d - r^2 / (2 R1) - r^2 / (2 R2), so Hertz's contact surface has the curvature (1 - share) / R1 -
    # share / R2: none between like balls, and a radius of 31 mm, hollow in the softer ball, in the unlike pair.
    share = compliance[0] / sum(compliance)
    assert share == pytest.approx({"unlike": 0.7913, "soft": 0.5, "stiff": 0.5}[pair], abs=1e-4)
    assert (1.0 - share) / radii[0] - share / radii[1] == pytest.approx({"unlike": -31.89, "soft": 0.0, "stiff": 0.0}[pair], abs=0.01)
    # Sideways at the first point each half-space has (1 + 2 nu) / 2 of the pressure: 0.80 in the soft material, 0.70 in the
    # stiffer one. By hand: near the axis the surface under Hertz's pressure draws in by (1 - 2 nu)(1 + nu) p0 r / (2 E), which
    # is one strain along and across the surface, and Hooke's law with stress zz = -p0 gives that stress from it. Here against
    # three formulas of ``hertz_sphere`` that were typed apart (on the axis; along and across the surface).
    for mine, other, r_mine, r_other in ((upper, lower, *radii), (lower, upper, *radii[::-1])):
        fields = hertz_sphere(force, r_mine, mine.youngs_modulus, mine.poisson_ratio, radius_2=r_other, modulus_2=other.youngs_modulus,
                              poisson_2=other.poisson_ratio)
        for there in (fields["axis_stress_r"](0.0), fields["surface_radial_stress"](0.0), fields["surface_hoop_stress"](0.0)):
            assert float(there) == pytest.approx(-0.5 * (1.0 + 2.0 * mine.poisson_ratio) * p0, rel=1e-12)

    m1, m2 = (4.0 / 3.0 * math.pi * m.density * r**3 for m, r in zip((upper, lower), radii, strict=True))
    stiffness = 4.0 / 3.0 * modulus * math.sqrt(radius)

    def motion(t, y):  # heights and speeds of the two centres; they overlap by y[1] - y[0]
        push = stiffness * max(y[1] - y[0], 0.0) ** 1.5
        return [y[2], y[3], push / m1, -push / m2]

    def apart(t, y):
        return y[1] - y[0] if t > 0.1 * ref["contact_time"] else 1.0

    apart.terminal, apart.direction = True, -1
    v1, v2 = -speed * m2 / (m1 + m2), speed * m1 / (m1 + m2)
    path = solve_ivp(motion, (0.0, 2.0 * ref["contact_time"]), [0.0, 0.0, v1, v2], events=apart, rtol=1e-10, atol=1e-16,
                     max_step=ref["contact_time"] / 500, dense_output=True)
    # measured: contact time 2e-10 off, approach 8e-10, force 1.3e-9, speeds 1.9e-9, impulse 1e-9 (the integration is asked for 1e-10)
    off = [path.t[-1] / ref["contact_time"] - 1.0]
    overlap = np.diff(path.sol(np.linspace(0.0, path.t[-1], 20001))[:2], axis=0)[0]
    off += [overlap.max() / d - 1.0, stiffness * overlap.max() ** 1.5 / force - 1.0, path.y[2, -1] / -v1 - 1.0, path.y[3, -1] / -v2 - 1.0,
            m1 * (path.y[2, -1] - v1) / ref["impulse"] - 1.0]
    print(f"[measured] {pair} pair: two masses on Hertz's spring against hertz_impact, contact time, approach, force, the two speeds "
          f"and the impulse off by " + ", ".join(f"{value:+.1e}" for value in off))
    assert np.abs(off).max() < 2e-8  # each leaves with the speed it came with, turned round


@pytest.mark.parametrize(("divisions", "focus"), [(4, 0.0), (6, FOCUS)])
def test_a_quarter_ball_is_the_cut_of_the_whole_ball_between_two_flat_planes(divisions, focus):
    radius, centre = PAIRS["unlike"][1][0], (0.0, 0.0, PAIRS["unlike"][1][0])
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
    masses = [lumped_mass(mesh, {1: SOFT}).sum() for mesh in (quarter, whole)]
    assert 4.0 * masses[0] == pytest.approx(masses[1], rel=1e-12)
    with pytest.raises(ValueError, match="centre must lie on it"):
        quarter_ball_mesh(radius, divisions, centre=(1.0e-3, 0.0, 0.0))


# ------------------------------------------------------------------------------------- the balls against Hertz
def said(got: dict) -> str:
    n = numbers(got)
    return (f"force {n[0]:.4f}, contact time {n[1]:.3f}, approach {n[2]:.4f} of Hertz's impact; at the first point, over the pressure Hertz "
            f"gives for the force of that moment ({n[3]:.4f} of the impact's peak pressure): stress zz {n[4]:.4f} (upper) and {n[5]:.4f} (lower), "
            f"sideways {n[6]:.4f} and {n[7]:.4f}")


def as_held(got: dict, row: tuple) -> None:
    """The run gives the row that is written of it, and its contact neither lost nor let go of anything."""
    found = numbers(got)
    assert found[1] == pytest.approx(row[1], abs=TIME_REPEATS)
    assert (found[0], *found[2:]) == pytest.approx((row[0], *row[2:]), abs=REPEATS)
    assert got["released"] == 0 and got["missed"] == 0 and got["touching_at_the_end"] == 0 and got["active"] > 10


@pytest.mark.gpu
@pytest.mark.parametrize("scheme", SCHEMES)
@pytest.mark.parametrize("case", EVERY)
def test_two_balls_against_hertz_in_force_time_approach_and_stress_at_the_first_point(case, scheme):
    got = meet(case, scheme)
    print(f"[measured] two balls, {case}, {scheme}: {said(got)}; first corner node at {got['first'][0]:.3f} and {got['first'][1]:.3f} of the "
          f"contact radius, {got['across'][0]:.2f} and {got['across'][1]:.2f} element edges across it")
    assert got["scheme"] == scheme
    assert got["first"] == pytest.approx(MESH[case][0], abs=1e-3) and got["across"] == pytest.approx(MESH[case][1], abs=0.01)
    as_held(got, MEASURED[case][scheme])
    assert got["depth"] < 0.05  # the surfaces overlap by 4.4 % of the approach at most (nodes, coarse), 1.6 % with points on the fine mesh


@pytest.mark.gpu
@pytest.mark.parametrize("case", EVERY)
def test_at_the_first_point_contact_at_points_reads_a_little_low_in_both_balls_and_contact_at_nodes_high_in_the_one_with_the_coarser_mesh(case):
    """The statement of the two methods between two bodies, on the numbers held above.

    The two balls have one and the same pressure at the first point of contact, the one Hertz's static law gives for the force
    of that moment, so their two readings of stress zz should both be that pressure.

    Contact at points is below it in both balls: by 4.0 % at most once two element edges span the contact radius on both sides,
    by 2.5 % on the fine mesh, and the two balls are 2.6 % of the pressure apart at most. Over the peak pressure of Hertz's
    impact the same readings look 0.4 to 1.0 points better, because the run carries 1 to 3 % more force than the theory.

    Contact at nodes is too high in one ball: the one whose first corner node lies further from the first point of contact,
    whichever material it is of. That is the softer ball where the meshes keep 2 cells to 3 (9 to 10 % too high), the stiffer
    one where the softer has 16 or 14 cells against 18 (31 and 26 %), and between two like balls the one with a cell less
    across its radius (18 and 15 %). The other ball reads from 1 % below to 6 % above."""
    at_points, at_nodes = (np.array(meet(case, scheme)["zz"]) for scheme in ("points", "nodes"))
    pressing = meet(case, "points")["pressing"]
    off = {"points": np.abs(at_points - 1.0).max(), "nodes": np.abs(at_nodes - 1.0).max()}
    apart = {"points": abs(at_points[0] - at_points[1]), "nodes": abs(at_nodes[0] - at_nodes[1])}
    print(f"[measured] two balls, {case}: furthest from Hertz for the force of the moment {100 * off['points']:.1f} % (points) and "
          f"{100 * off['nodes']:.1f} % (nodes); the two balls apart by {100 * apart['points']:.1f} % (points) and {100 * apart['nodes']:.1f} % "
          f"(nodes); points over the peak pressure of Hertz's impact {pressing * at_points[0]:.4f} and {pressing * at_points[1]:.4f}")
    coarser = int(np.argmax(MESH[case][0]))  # the ball whose first corner node lies further from the first point of contact
    assert coarser == (1 if case in ("cells_16_18", "cells_14_18") else 0)
    # nodes: 16.5, 9.0, 9.6, 31.5, 26.2, 17.6 and 14.8 % too high in that ball, which reads 32, 9.9, 4.6, 26, 20, 18 and 11 % of the
    # pressure more than the other one (cases in the order of ``CASES``)
    assert at_nodes[coarser] > 1.08 and at_nodes[coarser] - at_nodes[1 - coarser] > 0.04
    if coarser == 1:  # the softer ball has the finer mesh at the contact: now it is the stiffer one that reads too high
        assert at_nodes[1] > 1.25 and 1.05 < at_nodes[0] < 1.07
    # nodes 2.4 to 7.9 times as far off as points, and its two balls 2.6 times as far apart or more
    assert off["nodes"] > 2.0 * off["points"] and apart["nodes"] > 2.0 * apart["points"]
    if case == "coarse":  # 1.3 and 1.5 element edges across the contact radius: too few for either method
        assert 0.06 < off["points"] < 0.08  # measured 6.9 %
        return
    # points: 3.5, 2.5, 4.0, 3.3, 3.5 and 3.3 % below at most; 1.1, 1.8, 0.1, 2.6, 1.0 and 0.2 % apart
    assert at_points.max() < 1.0 and off["points"] < 0.045 and apart["points"] < 0.03
    if case == "fine":  # 2.8 and 3.2 edges across
        assert off["points"] < 0.03
    assert np.abs(pressing * at_points - 1.0).max() < 0.035  # over the impact's peak pressure: 3.3 % at most (16 and 18 cells)


@pytest.mark.gpu
@pytest.mark.parametrize("case", RESOLVED)
def test_sideways_at_the_first_point_both_methods_miss_hertz_and_contact_at_nodes_by_more(case):
    """Sideways (stress xx = yy at the first point) a half-space under Hertz's pressure has (1 + 2 nu) / 2 of it: 0.80 in the
    soft material and 0.70 in the stiffer one (the reference test checks it). Both methods miss that, on every mesh.

    Between the unlike balls contact at points is 5.6 to 6.3 % below in the softer ball and 2.6 to 5.6 % above in the stiffer
    one; contact at nodes is 8 to 11 % below in the softer ball and from 8 % below to 2 % above in the stiffer one. Between
    two like balls both read below: points by 3 % (soft) and 0.6 % (stiffer), nodes by 5 to 7 %. So the part of the miss that
    has one sign in one ball and the other sign in the other appears between unlike balls only. Its cause was not found."""
    materials = PAIRS[CASES[case][0]][0]
    hertz_says = np.array([0.5 * (1.0 + 2.0 * m.poisson_ratio) for m in materials])
    at_points, at_nodes = (np.array(meet(case, scheme)["sideways"]) / hertz_says - 1.0 for scheme in ("points", "nodes"))
    print(f"[measured] two balls, {case}: sideways stress off Hertz's {hertz_says[0]:.2f} and {hertz_says[1]:.2f} of the pressure by "
          f"{100 * at_points[0]:+.1f} and {100 * at_points[1]:+.1f} % (points), {100 * at_nodes[0]:+.1f} and {100 * at_nodes[1]:+.1f} % (nodes)")
    if materials[0] is materials[1]:
        assert -0.035 < at_points.min() and at_points.max() < 0.0  # soft -3.1 and -2.6 %, stiffer -0.5 and -0.7 %
        assert -0.07 < at_nodes.min() and at_nodes.max() < -0.05  # soft -5.3 and -6.5 %, stiffer -6.1 and -5.4 %
        return
    assert -0.07 < at_points[0] < -0.05 and 0.02 < at_points[1] < 0.06  # -5.6, -5.6, -6.3, -5.8 and +4.7, +3.6, +5.6, +2.6 %
    assert at_nodes[0] < -0.08 and at_nodes[0] < at_points[0] - 0.02  # -9.5, TODO, -10.9, -8.2 %
    assert -0.085 < at_nodes[1] < 0.025  # +0.9, TODO, -7.7, -1.2 %


@pytest.mark.gpu
@pytest.mark.slow
def test_force_time_and_approach_hold_with_contact_at_points_however_the_meshes_meet_and_move_with_contact_at_nodes():
    """The unlike balls on the four meshes with two element edges or more across the contact radius. Contact at points gives one
    force to 0.4 %; that of contact at nodes moves by 2.6 % with the way the two meshes meet, so the methods agree to 0.4 %
    where the meshes keep 2 cells to 3 and are 1.9 % apart in force with 14 and 18 cells."""
    cases = ("medium", "fine", "cells_16_18", "cells_14_18")
    points, nodes = (np.array([numbers(meet(case, scheme))[:3] for case in cases]) for scheme in ("points", "nodes"))
    spread = {"points": np.ptp(points, axis=0), "nodes": np.ptp(nodes, axis=0)}
    apart = np.abs(points / nodes - 1.0)
    print("[measured] two balls, force, contact time and approach over Hertz's on the four meshes: with points they span "
          + ", ".join(f"{value:.4f}" for value in spread["points"]) + "; with nodes " + ", ".join(f"{value:.4f}" for value in spread["nodes"])
          + "; the methods apart by at most " + ", ".join(f"{case} {100 * value:.2f} %" for case, value in zip(cases, apart.max(axis=1), strict=True)))
    # points: force 1.0236 to 1.0274, contact time 0.979 to 0.982, approach 0.9833 to 0.9860
    assert spread["points"][0] < 0.006 and spread["points"][1] < 0.006 and spread["points"][2] < 0.005
    # nodes: force 1.0049 to 1.0308, contact time 0.982 to 0.989, approach 0.9875 to 0.9935
    assert spread["nodes"][0] > 0.02 and spread["nodes"][0] > 5.0 * spread["points"][0]
    assert apart[:2].max() < 6e-3  # 2 cells to 3: 0.33 % (force), 0.3 % (time), 0.43 % (approach) at most
    assert apart[3, 0] > 0.015  # 14 and 18 cells: 1.9 % apart in force
    for got in (points, nodes):  # both stiffer than Hertz: more force, less time, less approach
        assert np.all(got[:, 0] > 1.0) and np.all(got[:, 1] < 0.99) and np.all(got[:, 2] < 0.995)
    assert np.all(points[:, 0] > 1.02) and np.all(points[:, 1] < 0.985) and np.all(points[:, 2] < 0.99)


@pytest.mark.gpu
@pytest.mark.slow
def test_the_distance_from_hertz_goes_with_the_pair_and_the_speed_at_one_mesh_size_at_the_contact():
    """Why force, time and approach are 1 to 3 % off Hertz with contact at points, as far as the runs tell.

    Hertz's impact takes each ball for a half-space at the contact and for one mass that follows the contact with no waves.
    With one contact radius in Hertz's theory and elements of about one size at the contact, the force is 1.2 % above
    Hertz's between the two stiffer balls (contact radius 0.045 of both radii, 13.4 wave transits of a diameter in the contact
    time), 2.7 % between the unlike balls (0.068 and 0.045; 11.3 and 9.6), 3.1 % between the two soft balls (0.068 of both;
    10.7), and 4.7 % between the unlike balls at three times the speed (0.106 and 0.070; 9.1 and 7.7). So the distance goes with
    how far the balls are from what the theory takes them for; the runs do not tell the size of the contact from the waves.
    That it is the theory and not the engine is not shown: no third solver was run on these pairs."""
    ref = hertz("unlike", 3.0 * SPEED)
    assert ref["contact_to_radius"] == pytest.approx(0.1055, abs=1e-4) and len(ref.notes) == 1  # the function says so itself
    assert ref["wave_transits"] == pytest.approx(9.10, abs=0.01)
    assert [hertz(pair)["contact_to_radius"] for pair in ("stiff", "unlike", "soft")] == pytest.approx([0.0453, 0.0680, 0.0680], abs=1e-4)
    for scheme in SCHEMES:
        got = meet("medium", scheme, faster=3.0)
        print(f"[measured] two balls at three times the speed, medium, {scheme}: {said(got)}")
        as_held(got, FASTER[scheme])
        slow = meet("medium", scheme)
        # 1.7 and 1.6 times as far above in force, 1.8 and 1.9 times as far below in approach; the contact radius is 1.55 times as large
        assert got["force"] - 1.0 > 1.4 * (slow["force"] - 1.0) and 1.0 - got["approach"] > 1.4 * (1.0 - slow["approach"])
    force = [meet(case, "points", faster=faster)["force"] for case, faster in (("two_stiff", 1.0), ("medium", 1.0), ("two_soft", 1.0), ("medium", 3.0))]
    assert force == sorted(force) and force[0] < 1.015 and force[1] > 1.025 and force[3] > 1.045  # 1.0123, 1.0274, 1.0306, 1.0474
    # sideways, contact at points: further below in the softer ball at three times the speed
    assert meet("medium", "points", faster=3.0)["sideways"][0] < meet("medium", "points")["sideways"][0] < 0.80


@pytest.mark.gpu
@pytest.mark.slow
def test_at_four_times_the_penalty_both_methods_are_further_from_hertz_in_time_and_approach():
    """The numbers of this file are at the default penalty, and its softness hides part of the distance from Hertz: the surfaces
    overlap by 2.4 % (points) and 3.1 % (nodes) of the approach on the medium mesh, and by 1.1 and 0.8 % at four times the
    penalty. There the approach is 2.4 and 2.0 % below Hertz's in place of 1.7 and 1.2 %, and the contact time 2.7 and 2.4 %
    in place of 2.1 and 1.8 %. The two methods stay within 0.4 % of each other, and the stress at the first point moves by 1 %
    of the pressure or less (contact at nodes stays 7.7 % too high in the softer ball)."""
    rows = {}
    for scheme in SCHEMES:
        got, default = meet("medium", scheme, stiffer=4.0), meet("medium", scheme)
        print(f"[measured] two balls at four times the penalty, medium, {scheme}: {said(got)}; overlap {got['depth']:.4f} of the approach "
              f"against {default['depth']:.4f}")
        as_held(got, STIFFER[scheme])
        rows[scheme] = np.array(numbers(got))
        assert got["depth"] < 0.5 * default["depth"]  # TODO
        assert got["approach"] < default["approach"] - 0.005 and got["time"] < default["time"] - 0.004  # TODO
        assert np.abs(rows[scheme][4:6] - numbers(default)[4:6]).max() < 0.02  # TODO
    assert np.abs(rows["points"][:3] / rows["nodes"][:3] - 1.0).max() < 6e-3  # TODO
    assert rows["nodes"][4] > 1.06 and rows["points"][4:6].max() < 1.0


@pytest.mark.gpu
@pytest.mark.slow
@pytest.mark.parametrize("scheme", SCHEMES)
def test_whole_balls_against_the_quarter_model_the_same_with_contact_at_points_and_not_with_contact_at_nodes(scheme):
    """The coarse case with whole balls and no support. For the bodies the quarter with its two frictionless supports is the
    whole ball; for the contact that is so with contact at points (TODO) and not with contact at nodes, whose stress at
    the first point is TODO. So the stresses this file holds for contact at nodes are those of the quarter model."""
    whole, quarter = meet("coarse", scheme, whole=True), meet("coarse", scheme)
    moved = np.abs(np.subtract(numbers(whole), numbers(quarter)))
    print(f"[measured] two whole balls, coarse, {scheme}: {said(whole)}; against the quarter model the eight numbers move by "
          + ", ".join(f"{value:.1e}" for value in moved))
    assert whole["first"] == pytest.approx(MESH["coarse"][0], abs=1e-3) and whole["across"] == pytest.approx(MESH["coarse"][1], abs=0.01)
    as_held(whole, WHOLE[scheme])
    assert max(whole["felt"]) < 5e-7 and whole["balance"] < 5e-7 and whole["contact_energy"] < 1e-4
    if scheme == "points":
        assert moved.max() < 2e-3  # TODO
    else:
        assert moved[:4].max() < 2e-3  # TODO
        assert moved[4] > 5e-3 and moved[5] > 0.015  # TODO


# ------------------------------------------------------------------------------- equal and opposite, and the energy
@pytest.mark.gpu
@pytest.mark.parametrize("scheme", SCHEMES)
@pytest.mark.parametrize("case", EVERY)
def test_what_one_ball_gets_the_other_loses_and_the_energy_is_accounted_for(case, scheme):
    got = meet(case, scheme)
    print(f"[measured] two balls, {case}, {scheme}: momentum gained over the impulse of the pair {got['gained'][0] - 1.0:+.1e} and {got['gained'][1] + 1.0:+.1e} from "
          f"+1 and -1; mass times acceleration against the pair force {got['felt'][0]:.1e} and {got['felt'][1]:.1e} of the peak; balance {got['balance']:.1e}; "
          f"contact energy error {got['contact_energy']:.1e}; in the penalty {got['in_the_penalty']:.3f}; depth {got['depth']:.3f}; "
          f"impulse {got['impulse'] - 1.0:+.1e} from 1; restitution {got['restitution']:.5f}")
    # the impulse: what the contact says it gave the upper ball is what that ball has gained, and what the lower one has lost
    assert got["summed_every_step"]
    assert got["gained"][0] == pytest.approx(1.0, abs=4e-7) and got["gained"][1] == pytest.approx(-1.0, abs=4e-7)  # measured 4e-8 at most
    assert got["impulse"] == pytest.approx(1.0, abs=2e-4)  # 2 m v of the reduced mass: measured 3e-5 to 8e-5 short, as the restitution is
    # the force, at every output: each ball's mass times its acceleration along z is the pair force, with one sign and the other
    assert max(got["felt"]) < 9e-7  # measured 9e-8 of the largest force at most: single precision (see the next test)
    # the energy: the plain balance of the run, and what the contact created or lost, as the ball on a wall is held to
    assert got["balance"] < 8e-7  # measured 8e-8 at most
    assert got["contact_energy"] < 1e-4  # measured 3e-8 to 6e-6 with points, 8e-7 to 7.5e-5 with nodes: the limit of test_impact_wall.py
    assert got["friction"] == 0.0 and got["in_the_penalty"] < 0.05  # the energy is in the balls, not in the penalty springs: 4.1 % at most
    assert got["restitution"] == pytest.approx(1.0, abs=5e-4)  # measured 0.99984 to 0.99994: next to nothing stays behind as vibration


@pytest.mark.gpu
@pytest.mark.slow
@pytest.mark.parametrize("scheme", SCHEMES)
def test_in_double_precision_the_two_balls_push_each_other_to_round_off(scheme):
    """The few 1e-8 of the test above are the arithmetic of single precision, not the methods: both give every force they put on
    one body to the other with the opposite sign."""
    got, single = meet("coarse", scheme, dtype="float64"), meet("coarse", scheme)
    print(f"[measured] two balls in double precision, coarse, {scheme}: mass times acceleration against the pair force {got['felt'][0]:.1e} and "
          f"{got['felt'][1]:.1e} of the peak; momentum gained by the two together {got['gained'][0] + got['gained'][1]:+.1e} of the impulse; each against "
          f"the impulse of the pair {got['gained'][0] - 1.0:+.1e}; balance {got['balance']:.1e}")
    # measured 2e-16 and 3e-16, a unit in the last place of sums over 40,000 nodes; a hundred of them are let through
    assert max(got["felt"]) < 2e-14 and abs(got["gained"][0] + got["gained"][1]) < 2e-14
    assert got["gained"][0] == pytest.approx(1.0, abs=5e-9)  # the impulse the contact sums step by step: measured 1e-10 and 4e-10 off
    # and the numbers held above do not depend on the precision
    moved = np.abs(np.subtract(numbers(got), numbers(single)))
    print(f"[measured] two balls, coarse, {scheme}: double against single precision, the eight numbers held move by " + ", ".join(f"{value:.1e}" for value in moved))
    assert moved.max() < PRECISION
