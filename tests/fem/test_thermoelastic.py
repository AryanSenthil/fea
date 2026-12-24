"""The in-house thermal-stress chain against closed forms and CalculiX.

Point supports: ``with_points`` adds a "face" made of one collapsed triangle at a node, so a study can hold
single nodes and leave a body free to expand (a 3-2-1 support) through the ordinary ``Displacement`` support.
"""

import json

import numpy as np
import pytest

from fea.core.errors import InputError, NotSupportedError, SolverError
from fea.core.materials import Material
from fea.core.mesh import TET_EDGES, Mesh
from fea.core.study import StudySpec
from fea.core.testing import box_mesh
from fea.fem import thermal as th
from fea.fem import thermoelastic
from fea.fem.loads import THERMAL_QUAD_DEGREE, assemble_loads, resultant
from fea.fem.recovery import extrapolate_by_body
from fea.fem.shape import STIFFNESS_RULE_POINTS, tet10_shape, tet_rule, tet_rule_degree
from fea.fem.thermoelastic import solve_thermal_stress
from fea.verify import analytic

E, NU, ALPHA, K_COND = 210e9, 0.3, 12e-6, 50.0
T_REF = 293.15
STEEL = Material(name="steel", youngs_modulus=E, poisson_ratio=NU, density=7850.0, thermal_expansion=ALPHA, conductivity=K_COND)
#: Stress that should vanish, or match a state the elements hold exactly, relative to E alpha dT.
ROUND_OFF = 1e-10
#: Precision of a number in the CalculiX files: .frd 6 digits, .dat 7 digits.
FRD, DAT = 1e-5, 1e-6


def ids(*numbers):
    return {"by": "id", "ids": list(numbers)}


def rollers(*faces):
    return {"kind": "frictionless", "faces": ids(*faces)}


def held(face, **components):
    return {"kind": "displacement", "faces": ids(face), **components}


def fixed_temperature(face, value):
    return {"kind": "fixed_temperature", "faces": ids(face), "temperature": value}


def study(supports, thermal=(), loads=(), **extra) -> StudySpec:
    return StudySpec(name="ts", type="thermal_stress", materials=[{"material": "steel"}], supports=list(supports),
                     thermal=list(thermal), loads=list(loads), reference_temperature=T_REF, **extra)


# --------------------------------------------------------------------- meshes
def rebuilt(mesh: Mesh, *, nodes=None, tet_body=None) -> Mesh:
    out = Mesh(mesh.nodes if nodes is None else nodes, mesh.tets, mesh.tet_body if tet_body is None else tet_body,
               mesh.tris, mesh.tri_face, mesh.tri_tet, mesh.tri_local)
    out.validate()
    return out


def distorted(size, divisions, amount=0.15) -> Mesh:
    """A box whose inner corner nodes are moved at random; the elements stay straight-sided."""
    box = box_mesh(size, divisions)
    nodes = box.nodes.copy()
    lo, hi = box.bbox()
    corners = np.unique(box.tets[:, :4])
    inner = corners[np.all((nodes[corners] > lo + 1e-9) & (nodes[corners] < hi - 1e-9), axis=1)]
    step = amount * min(s / d for s, d in zip(size, divisions, strict=True))
    nodes[inner] += step * np.random.default_rng(3).uniform(-1, 1, (len(inner), 3))
    ends = box.tets[:, TET_EDGES]
    nodes[box.tets[:, 4:]] = 0.5 * (nodes[ends[..., 0]] + nodes[ends[..., 1]])
    return rebuilt(box, nodes=nodes)


R_IN, R_OUT, HEIGHT = 0.6, 1.0, 0.2


def quarter_cylinder(n_radius: int, n_angle: int, n_height: int = 1) -> Mesh:
    """A quarter of a thick cylinder: every node of a box, mid-edge ones too, moved onto cylinders.

    Faces: 1 inner, 2 outer, 3 on y = 0, 4 on x = 0, 5 and 6 the ends.
    """
    box = box_mesh((1.0, 1.0, HEIGHT), (n_radius, n_angle, n_height))
    r, t = R_IN + (R_OUT - R_IN) * box.nodes[:, 0], 0.5 * np.pi * box.nodes[:, 1]
    return rebuilt(box, nodes=np.column_stack([r * np.cos(t), r * np.sin(t), box.nodes[:, 2]]))


def with_points(mesh: Mesh, points: dict[int, tuple[float, float, float]]) -> Mesh:
    """Add one-node faces: face id -> coordinates of an existing node."""
    nodes = []
    for x in points.values():
        gap = np.linalg.norm(mesh.nodes - np.asarray(x), axis=1)
        nodes.append(int(gap.argmin()))
        assert gap.min() < 1e-9
    zeros = np.zeros(len(points), dtype=np.int64)
    return Mesh(mesh.nodes, mesh.tets, mesh.tet_body, np.vstack([mesh.tris, np.repeat(np.array(nodes)[:, None], 6, axis=1)]),
                np.concatenate([mesh.tri_face, list(points)]), np.concatenate([mesh.tri_tet, zeros]),
                np.concatenate([mesh.tri_local, zeros]))


def three_two_one(mesh: Mesh, origin, on_x, on_y) -> tuple[Mesh, list]:
    """Hold only the six rigid-body motions: all of u at ``origin``, uy and uz at ``on_x``, uz at ``on_y``."""
    supports = [held(101, ux=0.0, uy=0.0, uz=0.0), held(102, uy=0.0, uz=0.0), held(103, uz=0.0)]
    return with_points(mesh, {101: origin, 102: on_x, 103: on_y}), supports


def ip_points(mesh: Mesh) -> np.ndarray:
    return np.einsum("qa,eai->eqi", tet10_shape(tet_rule(4)[0]), mesh.nodes[mesh.tets])


# ------------------------------------------------------------- free expansion
def test_load_stiffness_and_recovery_share_one_rule():
    for a, b in zip(tet_rule_degree(THERMAL_QUAD_DEGREE), tet_rule(STIFFNESS_RULE_POINTS), strict=True):
        assert np.array_equal(a, b)
    for points, degree in thermoelastic.THERMAL_DEGREE_FOR_POINTS.items():  # the same for every rule on offer
        for a, b in zip(tet_rule_degree(degree), tet_rule(points), strict=True):
            assert np.array_equal(a, b), points


@pytest.mark.parametrize("points", [4, 14, 15, 24])
def test_free_expansion_of_a_curved_mesh_is_stress_free_under_every_rule(points):
    """One rule for the stiffness, the thermal load and the recovery: no false stress, whichever rule it is.

    Measured: 5e-14 to 1.4e-13 of E alpha dT. With the load alone on another rule the same body shows a false stress
    of 3.0e-2 to 5.6e-2 (12 strongly curved elements), so the zero is not trivial.
    """
    mesh, supports = three_two_one(quarter_cylinder(1, 2), (R_IN, 0, 0), (R_OUT, 0, 0), (0, R_OUT, 0))
    dT = 120.0
    size, want = E * ALPHA * dT, ALPHA * dT * (mesh.nodes - np.array([R_IN, 0.0, 0.0]))
    spec = study(supports, [fixed_temperature(1, T_REF + dT)])
    s = solve_thermal_stress(mesh, spec, {1: STEEL}, rule_points=points, conductivity_points=points)
    assert s.stress_ip.shape == s.strain_ip.shape == (mesh.n_tets, points, 6)
    assert s.stats["rule_points"] == points and s.stats["conductivity_points"] == points
    print(f"{points} points: stress {np.abs(s.stress_ip).max() / size:.1e} of E alpha dT")
    assert np.abs(s.stress_ip).max() < ROUND_OFF * size and np.abs(s.stress).max() < ROUND_OFF * size
    assert np.abs(s.displacement - want).max() < ROUND_OFF * np.abs(want).max()

    def other_rule(*args, **options):
        return assemble_loads(*args, **{**options, "thermal_degree": 4 if points == 4 else 2})

    mixed = solve_thermal_stress(mesh, spec, {1: STEEL}, rule_points=points, loads=other_rule)
    false_stress = np.abs(mixed.stress_ip).max() / size
    print(f"{points} points, the load on another rule: {false_stress:.1e}")
    assert false_stress > 1e-2


@pytest.mark.parametrize("shape", ["box", "cylinder"])
def test_free_uniform_expansion_is_stress_free(shape):
    """Straight and strongly curved elements: u = alpha dT (x - x_origin), no stress, no reactions."""
    if shape == "box":
        mesh, supports = three_two_one(distorted((0.4, 0.3, 0.2), (4, 3, 2)), (0, 0, 0), (0.4, 0, 0), (0, 0.3, 0))
        origin = np.zeros(3)
    else:
        mesh, supports = three_two_one(quarter_cylinder(1, 2), (R_IN, 0, 0), (R_OUT, 0, 0), (0, R_OUT, 0))
        origin = np.array([R_IN, 0.0, 0.0])
    dT = 120.0
    s = solve_thermal_stress(mesh, study(supports, [fixed_temperature(1, T_REF + dT)]), {1: STEEL})
    assert np.abs(s.temperature - T_REF - dT).max() < 1e-9
    size = E * ALPHA * dT
    want = ALPHA * dT * (mesh.nodes - origin)
    error_u = np.abs(s.displacement - want).max() / np.abs(want).max()
    ref = analytic.restrained_thermal_stress(E, NU, ALPHA, dT, restraint="free")
    error_e = np.abs(s.strain_ip[..., :3] / ref.values["strain_xx"] - 1.0).max()
    print(f"{shape}: stress / (E alpha dT) {np.abs(s.stress_ip).max() / size:.1e} (points), {np.abs(s.stress).max() / size:.1e} "
          f"(nodes); displacement {error_u:.1e}; strain {error_e:.1e}")
    assert np.abs(s.stress_ip).max() < ROUND_OFF * size and np.abs(s.stress).max() < ROUND_OFF * size
    assert error_u < ROUND_OFF and error_e < ROUND_OFF
    assert np.abs(s.reaction_force).max() < ROUND_OFF * np.abs(s.load).max()


def _linear_field(x: np.ndarray, g0: float, g: float) -> tuple[np.ndarray, np.ndarray]:
    """dT = g0 + g x and its stress-free displacement, zero at the origin with no rotation there."""
    a, b, c = x.T
    return g0 + g * a, ALPHA * np.column_stack([g0 * a + 0.5 * g * (a * a - b * b - c * c), (g0 + g * a) * b, (g0 + g * a) * c])


def test_free_expansion_under_a_linear_field_is_stress_free_on_straight_elements():
    """The temperatures are solved from two held faces; the displacement is quadratic, which TET10 holds exactly."""
    L, g0, g = 0.4, 20.0, 250.0
    mesh, supports = three_two_one(distorted((L, 0.3, 0.2), (4, 3, 2)), (0, 0, 0), (L, 0, 0), (0, 0.3, 0))
    spec = study(supports, [fixed_temperature(1, T_REF + g0), fixed_temperature(2, T_REF + g0 + g * L)])
    s = solve_thermal_stress(mesh, spec, {1: STEEL})
    dT, want = _linear_field(mesh.nodes, g0, g)
    size = E * ALPHA * dT.max()
    print(f"linear field, straight: stress {np.abs(s.stress_ip).max() / size:.1e}, displacement "
          f"{np.abs(s.displacement - want).max() / np.abs(want).max():.1e}")
    assert np.abs(s.delta_t - dT).max() < 1e-9
    assert np.abs(s.stress_ip).max() < ROUND_OFF * size and np.abs(s.stress).max() < ROUND_OFF * size
    assert np.abs(s.displacement - want).max() < ROUND_OFF * np.abs(want).max()


def test_free_expansion_under_a_linear_field_converges_on_curved_elements():
    """Not zero to round-off: a displacement quadratic in x is outside what a curved TET10 can hold.

    The false stress has to vanish with refinement instead, at second order once the mesh is fine enough.
    """
    errors = []
    for n in (1, 2, 4, 8):
        mesh, supports = three_two_one(quarter_cylinder(n, 2 * n), (R_IN, 0, 0), (R_OUT, 0, 0), (0, R_OUT, 0))
        dT, _ = _linear_field(mesh.nodes, 20.0, 100.0)
        s = solve_thermal_stress(mesh, study(supports), {1: STEEL}, temperature=T_REF + dT)
        errors.append(np.abs(s.stress_ip).max() / (E * ALPHA * dT.max()))
    rates = np.log2(np.array(errors[:-1]) / np.array(errors[1:]))
    print(f"linear field, curved, 2, 4, 8, 16 elements per 90 degrees: false stress {[f'{e:.1e}' for e in errors]}, rates {np.round(rates, 2).tolist()}")
    assert errors[-1] < 3e-3 and np.all(rates > 1.3) and rates[-1] > 1.7  # measured 1.9e-3 and 1.53, 1.48, 1.87


# ----------------------------------------------------------- restrained states
@pytest.mark.parametrize("restraint, supports", [
    ("axial", [rollers(1, 2, 3, 5)]), ("biaxial", [rollers(1, 2, 3, 4, 5)]),
    ("triaxial", [rollers(1, 2, 3, 4, 5, 6)]), ("triaxial", [{"kind": "fixed", "faces": ids(1, 2, 3, 4, 5, 6)}]),
])
def test_restrained_block(restraint, supports):
    mesh, dT = distorted((0.4, 0.1, 0.1), (5, 2, 2)), 80.0
    s = solve_thermal_stress(mesh, study(supports, [fixed_temperature(3, T_REF + dT)]), {1: STEEL})
    ref = analytic.restrained_thermal_stress(E, NU, ALPHA, dT, restraint=restraint)
    want = ref.fields["stress"](np.zeros((1, 3)))
    size = abs(ref.values["blocked_stress"])
    strain = [ref.values[f"strain_{c}"] for c in ("xx", "yy", "zz")]
    print(f"{restraint}: stress error {np.abs(s.stress_ip - want).max() / size:.1e} of {size:.4g} Pa")
    assert np.abs(s.stress_ip - want).max() < ROUND_OFF * size and np.abs(s.stress - want).max() < ROUND_OFF * size
    assert np.abs(s.strain_ip[..., :3] - strain).max() < ROUND_OFF * ALPHA * dT
    # the wall at x = L pushes back with sigma * area
    wall = s.reaction_force[mesh.face_nodes(2)][:, 0].sum()
    if supports[0]["kind"] == "frictionless":
        assert wall == pytest.approx(ref.values["blocked_stress"] * 0.01, rel=1e-9)
    assert s.stats["force_imbalance"] < 1e-12 and s.stats["structural_residual"] < 1e-11


def test_slab_temperatures_feed_an_axially_restrained_bar():
    """Faces y0 and y1 held at two temperatures, the bar blocked along x, free in y and z.

    T is linear through the thickness and the stress is the restrained-bar value of the local temperature.
    """
    L, W, D, cold, hot = 0.4, 0.1, 0.08, 310.0, 430.0
    mesh = with_points(distorted((L, W, D), (5, 3, 2)), {101: (0, 0, 0), 102: (0, W, 0)})
    supports = [rollers(1, 2), held(101, uy=0.0, uz=0.0), held(102, uz=0.0)]
    s = solve_thermal_stress(mesh, study(supports, [fixed_temperature(3, cold), fixed_temperature(4, hot)]), {1: STEEL})
    slab = analytic.slab_conduction(W, K_COND, left=("temperature", cold), right=("temperature", hot))
    assert np.abs(s.temperature - slab.fields["temperature"](mesh.nodes[:, 1])).max() < 1e-10 * hot
    # reaction_heat: k A (hot - cold) / W in at the hot face, the same out at the cold one
    power = slab.values["heat_in_right"] * L * D
    assert s.reaction_heat[mesh.face_nodes(4)].sum() == pytest.approx(power, rel=1e-10)
    assert s.reaction_heat[mesh.face_nodes(3)].sum() == pytest.approx(-power, rel=1e-10)
    assert s.stats["heat_imbalance"] < 1e-11 and s.stats["heat_in"] == pytest.approx(power, rel=1e-10)
    assert np.abs(s.heat_flux[:, 1] - slab.fields["heat_flux"](0.0)).max() < 1e-9 * abs(slab.values["heat_in_right"])

    def stress(y):
        dT = slab.fields["temperature"](y) - T_REF
        return analytic.restrained_thermal_stress(E, NU, ALPHA, 1.0, restraint="axial").values["blocked_stress"] * dT

    size = np.abs(stress(W))
    y_ip = ip_points(mesh)[..., 1]
    error_ip = np.abs(s.stress_ip[..., 0] - stress(y_ip)).max() / size
    error_node = np.abs(s.stress[:, 0] - stress(mesh.nodes[:, 1])).max() / size
    print(f"slab into restrained bar: axial stress error {error_ip:.1e} (points), {error_node:.1e} (nodes); "
          f"others {np.abs(s.stress_ip[..., 1:]).max() / size:.1e}")
    assert error_ip < ROUND_OFF and error_node < ROUND_OFF and np.abs(s.stress_ip[..., 1:]).max() < ROUND_OFF * size
    y, z = mesh.nodes[:, 1], mesh.nodes[:, 2]
    g0, g = cold - T_REF, (hot - cold) / W
    want = (1 + NU) * ALPHA * np.column_stack([0 * y, g0 * y + 0.5 * g * (y * y - z * z), (g0 + g * y) * z])
    assert np.abs(s.displacement - want).max() < ROUND_OFF * np.abs(want).max()


# --------------------------------------------------------------- two materials
STRIP = {"L": 20e-3, "t1": 1e-3, "t2": 1e-3}


def bimetal(nx: int, ny: int, nz: int, width: float, nu: float, dT: float, sides=(5,)):
    """Half of a two-layer strip (symmetry planes x = 0 and z = 0), heated by dT; ``sides`` slide on rollers."""
    L, t1, t2 = STRIP.values()
    box = box_mesh((L, t1 + t2, 0.5 * width), (nx, 2 * ny, nz))
    below = box.nodes[box.tets[:, :4], 1].mean(axis=1) < t1
    mesh = with_points(rebuilt(box, tet_body=np.where(below, 1, 2)), {101: (0, 0, 0)})
    layers = {1: Material(name="low", youngs_modulus=140e9, poisson_ratio=nu, density=8000.0, thermal_expansion=1.2e-6),
              2: Material(name="high", youngs_modulus=100e9, poisson_ratio=nu, density=8400.0, thermal_expansion=19e-6)}
    s = solve_thermal_stress(mesh, study([rollers(1, *sides), held(101, uy=0.0)]), layers, temperature=T_REF + dT)
    x, y, z = mesh.nodes.T
    line = np.flatnonzero((np.abs(y - t1) < 1e-12) & (np.abs(z) < 1e-12) & (x < 0.6 * L))  # away from the free end
    curvature = -2.0 * np.polyfit(x[line], s.displacement[line, 1], 2)[0]  # kappa = d(strain)/dy = -d2(uy)/dx2
    ref = analytic.bimetal_strip(t1, t2, 140e9, 100e9, 1.2e-6, 19e-6, dT, length=L)
    return mesh, s, curvature, ref


def test_bimetal_curvature_approaches_timoshenko():
    errors = {}
    for divisions in ((5, 1, 1), (10, 1, 1), (20, 2, 1), (40, 4, 2)):
        mesh, s, curvature, ref = bimetal(*divisions, width=1e-3, nu=0.3, dT=100.0)
        errors[mesh.n_nodes] = curvature / ref.values["curvature"] - 1.0
        assert np.abs(s.reaction_force.sum(axis=0)).max() < 1e-9 * np.abs(s.load).max()
    print(f"bimetal curvature {ref.values['curvature']:.4f} 1/m, relative error by node count: "
          + ", ".join(f"{n}: {e:+.1e}" for n, e in errors.items()))
    size = np.abs(list(errors.values()))
    assert np.all(np.diff(size) < 0.0) and size[-1] < 1e-3


def test_bimetal_stress_in_each_layer():
    """With nu = 0 and rollers on both sides the beam formula is the 3D answer, away from the free end.

    (With free sides the two layers also pull on each other across the width, which the formula leaves out.)
    """
    mesh, s, curvature, ref = bimetal(20, 2, 1, width=1e-3, nu=0.0, dT=100.0, sides=(5, 6))
    x = ip_points(mesh)
    middle = x[..., 0] < 0.5 * STRIP["L"]
    peak = ref.values["max_abs_stress"]
    error = np.abs(s.stress_ip[..., 0] - ref.fields["stress"](x[..., 1]))[middle].max() / peak
    # the stress jumps at the interface: per-body nodal values show both sides, the contract field their mean
    field = extrapolate_by_body(mesh, s.stress_ip)
    centre = int(np.flatnonzero(np.all(np.abs(mesh.nodes - [0.0, STRIP["t1"], 0.0]) < 1e-12, axis=1))[0])
    sides = []
    for body in (1, 2):
        nodes, values = field.for_body(body)
        sides.append(values[nodes == centre][0, 0])
    print(f"bimetal, nu = 0: curvature error {curvature / ref.values['curvature'] - 1:+.1e}, axial stress error {error:.1e} of the peak; "
          f"interface {sides[0]:.4g} and {sides[1]:.4g} Pa for {ref.values['stress_interface_1']:.4g} and {ref.values['stress_interface_2']:.4g}")
    assert error < 1e-8 and abs(curvature / ref.values["curvature"] - 1.0) < 1e-8
    assert sides == pytest.approx([ref.values["stress_interface_1"], ref.values["stress_interface_2"]], rel=1e-8)
    assert s.stress[centre, 0] == pytest.approx(np.mean(sides), rel=1e-12)


def test_one_body_with_another_stress_free_temperature():
    """A temperature change on one body adds to the solved field there, and only there.

    Two blocks side by side along y, blocked along x and z: with nu = 0 each carries -E alpha times its own
    change along x, and nothing couples them.
    """
    box = distorted((0.4, 0.2, 0.1), (4, 2, 1), amount=0.0)
    second = box.nodes[box.tets[:, :4], 1].mean(axis=1) > 0.1
    mesh = rebuilt(box, tet_body=np.where(second, 2, 1))
    soft = STEEL.model_copy(update={"name": "soft", "poisson_ratio": 0.0})
    spec = study([rollers(1, 2, 3, 5, 6)], [fixed_temperature(1, T_REF + 50.0)],
                 [{"kind": "temperature_change", "bodies": ids(2), "delta": -30.0, "amplitude": "shrink"}],
                 amplitudes=[{"name": "shrink", "points": [(0.0, 0.0), (1.0, 1.0)]}])
    for time, second_dT in ((None, 20.0), (0.0, 50.0), (0.5, 35.0)):
        s = solve_thermal_stress(mesh, spec, {1: soft, 2: soft}, time=time)
        want = -E * ALPHA * np.where(second, second_dT, 50.0)
        assert np.abs(s.stress_ip[..., 0] - want[:, None]).max() < ROUND_OFF * E * ALPHA * 50.0, time
        assert np.array_equal(s.extra_delta_t, np.where(second, second_dT - 50.0, 0.0))
        assert any("does not include" in n for n in s.notes)


# ------------------------------------------------------------- thick cylinder
def test_thick_cylinder_with_a_radial_temperature_difference():
    """Inner wall at 400 K, outer at 300 K, no axial strain. Error against mesh density for all fields."""
    hot, cold = 400.0, 300.0
    spec = study([rollers(3, 4, 5, 6)], [fixed_temperature(1, hot), fixed_temperature(2, cold)])
    ref = analytic.cylinder_thermal_stress(R_IN, R_OUT, E, NU, ALPHA, hot, cold, ends="plane_strain", reference_temperature=T_REF)
    size = E * ALPHA * (hot - cold)
    rows = []
    for n in (2, 4, 8):
        mesh = quarter_cylinder(n, 2 * n)
        s = solve_thermal_stress(mesh, spec, {1: STEEL})
        r = np.hypot(*mesh.nodes[:, :2].T)
        radial = np.einsum("ni,ni->n", s.displacement[:, :2], mesh.nodes[:, :2]) / r
        u = ref.fields["radial_displacement"](r)
        inner = mesh.face_nodes(1)
        hoop = np.einsum("ni,ni->n", s.stress[inner][:, [0, 1, 3]], np.column_stack([  # t . sigma . t with t = (-y, x) / r
            mesh.nodes[inner, 1] ** 2, mesh.nodes[inner, 0] ** 2, -2 * mesh.nodes[inner, 0] * mesh.nodes[inner, 1]])) / R_IN**2
        rows.append((
            np.abs(s.temperature - ref.fields["temperature"](r)).max() / (hot - cold), np.abs(radial - u).max() / np.abs(u).max(),
            np.abs(s.stress_ip - ref.fields["stress"](*np.moveaxis(ip_points(mesh), 2, 0))).max() / size,
            np.abs(s.stress - ref.fields["stress"](*mesh.nodes.T)).max() / size,
            np.abs(hoop / ref.values["hoop_stress_inner"] - 1.0).max(),
        ))
        assert s.stats["heat_imbalance"] < 1e-11 and s.stats["force_imbalance"] < 1e-11
    rows = np.array(rows)
    rates = np.log2(rows[:-1] / rows[1:])
    for name, errors, rate in zip(("temperature", "radial displacement", "stress at points", "stress at nodes", "hoop stress, inner wall"),
                                  rows.T, rates.T, strict=True):
        print(f"cylinder, {name}: {[f'{e:.1e}' for e in errors]} at 2, 4, 8 elements through the wall, rates {np.round(rate, 2).tolist()}")
    assert np.all(rows[-1] < [1e-4, 5e-4, 6e-3, 1e-2, 3e-2]) and np.all(rates > 1.4)


def test_cylinder_with_free_ends_needs_no_axial_force():
    """Pull the end by the closed-form axial strain: the net axial reaction must vanish as the mesh is refined."""
    hot, cold = 400.0, 300.0
    ref = analytic.cylinder_thermal_stress(R_IN, R_OUT, E, NU, ALPHA, hot, cold, ends="free_ends", reference_temperature=T_REF)
    stretch = ref.values["uniform_axial_strain"] * HEIGHT
    spec = study([rollers(3, 4, 5), held(6, uz=stretch)], [fixed_temperature(1, hot), fixed_temperature(2, cold)])
    force = []
    for n in (1, 2, 4):
        mesh = quarter_cylinder(n, 2 * n)
        s = solve_thermal_stress(mesh, spec, {1: STEEL})
        force.append(abs(s.reaction_force[mesh.face_nodes(6), 2].sum()) / (E * ALPHA * (hot - cold) * 0.25 * np.pi * (R_OUT**2 - R_IN**2)))
    print(f"cylinder with free ends: net axial force / (E alpha dT A) {[f'{f:.1e}' for f in force]}")
    assert force[2] < 1e-4 and force[0] > 4 * force[1] > 16 * force[2]


# -------------------------------------------------------------- loads in time
def test_everything_ramps_together():
    """A heat flow, a pressure and a wall movement on their own histories, at three times, on a bar blocked along x."""
    L, area, power, pull, move = 0.4, 0.01, 200.0, 3.0e6, 1.0e-4
    histories = [{"name": "heat", "points": [(0.0, 0.0), (10.0, 1.0)]}, {"name": "wall", "points": [(0.0, 0.0), (5.0, 1.0)]},
                 {"name": "press", "points": [(0.0, 1.0), (10.0, 0.0)]}]
    mesh = distorted((L, 0.1, 0.1), (5, 2, 2))
    spec = study(
        [rollers(1, 3, 5), held(2, ux=move) | {"amplitude": "wall"}],
        # heat enters through y1 and leaves through y0: linear in y, so with rollers on y0 the axial stress is local
        [{"kind": "heat_flow", "faces": ids(4), "power": power, "amplitude": "heat"}, fixed_temperature(3, T_REF)],
        [{"kind": "pressure", "faces": ids(6), "magnitude": pull, "amplitude": "press"}], amplitudes=histories)
    slope = power / (L * 0.1) / K_COND  # K/m at full power
    for time, heat, wall, press in ((0.0, 0.0, 0.0, 1.0), (2.5, 0.25, 0.5, 0.75), (10.0, 1.0, 1.0, 0.0), (None, 1.0, 1.0, 1.0)):
        s = solve_thermal_stress(mesh, spec, {1: STEEL}, time=time)
        assert np.abs(s.delta_t - heat * slope * mesh.nodes[:, 1]).max() < 1e-9
        assert s.reaction_heat.sum() == pytest.approx(-heat * power, rel=1e-9, abs=1e-9)
        total, _ = resultant(mesh, s.reaction_force)
        assert total == pytest.approx([0.0, 0.0, press * pull * L * 0.1], rel=1e-9, abs=1e-6 * pull * area)
        # mean axial stress from the wall force: E (move / L) - E alpha mean(dT) - nu * pressure on the z faces
        want = area * (E * wall * move / L - E * ALPHA * heat * slope * 0.05 - NU * press * pull)
        assert s.reaction_force[mesh.face_nodes(2), 0].sum() == pytest.approx(want, rel=1e-9), time


def test_transient_temperatures_can_be_passed_in():
    """One time of a transient run gives the stress at that time; nothing is claimed about its heat flow."""
    metal = STEEL.model_copy(update={"specific_heat": 460.0})
    mesh, thermal = distorted((0.1, 0.05, 0.05), (4, 2, 2)), [fixed_temperature(1, 400.0)]
    spec = study([rollers(1, 2, 3, 4, 5, 6)], thermal, thermal_options={"transient": True})
    with pytest.raises(NotSupportedError) as err:
        solve_thermal_stress(mesh, spec, {1: metal})
    assert err.value.code == "transient_thermal_stress"
    run = th.solve_transient(th.assemble_thermal(mesh, spec, {1: metal}), th.assemble_capacity(mesh, {1: metal}),
                             initial=T_REF, duration=100.0, dt=10.0)
    s = solve_thermal_stress(mesh, spec, {1: metal}, temperature=run.temperatures[3])
    assert np.array_equal(s.temperature, run.temperatures[3]) and s.reaction_heat is None and s.heat_flux is None
    # blocked on all sides, T a function of x only: the axial stress is the restrained value of the mean change
    mean = th.assemble_capacity(mesh, {1: metal}).sum(axis=0).A1 @ s.delta_t / (7850.0 * 460.0 * 0.1 * 0.05 * 0.05)
    wall = -s.reaction_force[mesh.face_nodes(1), 0].sum() / 0.0025
    assert wall == pytest.approx(-E * ALPHA / (1 - 2 * NU) * mean, rel=2e-3)
    assert "not used" in " ".join(s.notes)


# ---------------------------------------------------- the interface and errors
def test_result_step_uses_the_contract_names():
    mesh = box_mesh((0.2, 0.1, 0.1), (2, 1, 1))
    s = solve_thermal_stress(mesh, study([rollers(1, 2, 3, 5)], [fixed_temperature(1, 350.0)]), {1: STEEL})
    step = s.result_step(2)
    assert step.kind == "static" and step.index == 2 and step.value == 1.0
    shapes = {name: values.shape for name, values in step.node_fields.items()}
    n = mesh.n_nodes
    assert shapes == {"displacement": (n, 3), "temperature": (n,), "stress": (n, 6), "strain": (n, 6), "reaction_force": (n, 3),
                      "reaction_heat": (n,), "heat_flux": (n, 3)}
    assert step.elem_fields["stress_ip"].shape == (mesh.n_tets, 4, 6)
    json.dumps(step.meta)


def test_the_solver_is_injected_for_both_systems():
    sizes = []

    def spy(A, b):
        sizes.append(A.shape[0])
        return th.default_solve(A, b)

    mesh = box_mesh((0.2, 0.1, 0.1), (2, 1, 1))
    spec = study([rollers(1, 2, 3, 5)], [fixed_temperature(1, 350.0)])
    s = solve_thermal_stress(mesh, spec, {1: STEEL}, solve=spy)
    assert sizes == [mesh.n_nodes - mesh.face_nodes(1).size, s.constraints.n_free]
    from fea.solvers.api import solve_linear

    other = solve_thermal_stress(mesh, spec, {1: STEEL}, solve=lambda A, b: solve_linear(A, b, backend="superlu", device="cpu").x)
    assert np.abs(other.stress_ip - s.stress_ip).max() < ROUND_OFF * np.abs(s.stress_ip).max()
    with pytest.raises(SolverError) as err:
        solve_thermal_stress(mesh, spec, {1: STEEL}, solve=lambda A, b: np.full(len(b), np.nan), temperature=350.0)
    assert err.value.code == "singular_system"


def test_bad_requests_are_refused_by_name():
    mesh = box_mesh((0.2, 0.1, 0.1), (2, 1, 1))
    supports, thermal = [rollers(1, 2, 3, 5)], [fixed_temperature(1, 350.0)]

    def code(spec, materials=None, **options):
        with pytest.raises((InputError, NotSupportedError)) as err:
            solve_thermal_stress(mesh, spec, materials or {1: STEEL}, **options)
        return err.value.code

    assert code(study(supports, thermal), {1: STEEL.model_copy(update={"thermal_expansion": None})}) == "missing_thermal_expansion"
    assert code(study(supports, thermal), {2: STEEL}) == "missing_material"
    assert code(study([rollers(1)], thermal)) == "unconstrained"
    assert code(study(supports)) == "unanchored_thermal"
    assert code(study(supports, thermal, temperature_from="r-1")) == "temperature_missing"
    assert code(study(supports, thermal, contacts=[{"faces_a": ids(1), "faces_b": ids(2)}])) == "contact_not_supported"
    assert code(study(supports), temperature=np.zeros(3)) == "bad_field"
    assert code(study(supports), temperature=-20.0) == "bad_field"
    assert code(study(supports, thermal), rule_points=11) == "bad_rule"
    assert thermoelastic.__all__ == ["ThermalStressSolution", "solve_thermal_stress"]


# ------------------------------------------------------------------ CalculiX
@pytest.mark.ccx
@pytest.mark.parametrize("case", ["two bodies", "curved"])
def test_same_mesh_thermal_stress_matches_calculix(tmp_path, case):
    """Temperatures and displacements from the .frd (6 digits), integration-point stress from the .dat (7 digits).

    "two bodies": straight elements, a clamped end, body heat (a temperature that is not linear in an element),
    a heat flow and a pressure. "curved": held wall temperatures only, because CalculiX integrates face and body
    loads on curved elements with fewer points than this chain does.
    """
    from fea.ccx.dat import ip_stress, read_dat
    from fea.ccx.frd import read_frd, to_result_steps
    from fea.ccx.model import write_deck
    from fea.ccx.runner import run_ccx
    from fea.ccx.steps_linear import thermal_stress_steps

    if case == "two bodies":
        mesh = distorted((0.1, 0.06, 0.04), (4, 3, 2))
        mesh.tet_body[:] = np.where(mesh.nodes[mesh.tets[:, :4], 0].mean(axis=1) < 0.05, 1, 2)
        alloy = Material(name="alloy", youngs_modulus=70e9, poisson_ratio=0.33, density=2700.0, thermal_expansion=23e-6, conductivity=160.0)
        materials = {1: STEEL, 2: alloy}
        spec = study(
            [{"kind": "fixed", "faces": ids(1)}],
            [fixed_temperature(1, 320.0), {"kind": "internal_heat", "bodies": ids(1), "power": 300.0}, {"kind": "heat_flow", "faces": ids(2), "power": 150.0}],
            [{"kind": "pressure", "faces": ids(6), "magnitude": 4.0e6}])
        spec = spec.model_copy(update={"materials": StudySpec(name="m", type="static", materials=[
            {"material": m, "bodies": ids(b)} for b, m in materials.items()]).materials})
    else:
        mesh, materials = quarter_cylinder(2, 3), {1: STEEL}
        spec = study([rollers(3, 4, 5)], [fixed_temperature(1, 400.0), fixed_temperature(2, 300.0)])
    s = solve_thermal_stress(mesh, spec, materials)

    head, _, tail = thermal_stress_steps(spec, mesh, materials).rpartition("*END STEP\n")
    write_deck(tmp_path / "ts.inp", mesh, spec, materials, head + "*EL PRINT, ELSET=EALL\nS\n*END STEP\n" + tail)
    run_ccx(tmp_path, "ts", threads=4)
    steps = to_result_steps(read_frd(tmp_path / "ts.frd"), mesh)
    dat = read_dat(tmp_path / "ts.dat")
    stress = ip_stress(dat.find("stresses", step=2)[-1], mesh)
    assert np.isfinite(stress).all()

    def off(ours, theirs):
        return np.abs(ours - theirs).max() / np.abs(theirs).max()

    errors = {
        "temperature": off(s.temperature, steps[0].node_fields["temperature"]),
        "displacement": off(s.displacement, steps[-1].node_fields["displacement"]),
        "nodal stress": off(s.stress, steps[-1].node_fields["stress"]) if case == "curved" else None,
        "stress at points": off(s.stress_ip, stress),
    }
    # CalculiX's RFL at a held node also contains the heat applied to that node
    heat = [t for t in dat.tables if t.name == "total heat generation" and t.step == 1]
    face = int(heat[0].set_name.removeprefix("NF"))
    applied = sum(t.f for t in s.thermal_system.terms if t.kind in ("internal_heat", "heat_flow")) if case == "two bodies" else np.zeros(mesh.n_nodes)
    on_face = mesh.face_nodes(face)
    errors["held heat"] = abs((s.reaction_heat + applied)[on_face].sum() / float(heat[0].values[0, 0]) - 1.0)
    print(f"CalculiX, {case}: " + ", ".join(f"{k} {v:.1e}" for k, v in errors.items() if v is not None)
          + f"; {STIFFNESS_RULE_POINTS} points, peak stress {np.abs(stress).max():.3g} Pa")
    assert errors["temperature"] < FRD and errors["displacement"] < FRD
    assert errors["stress at points"] < DAT and errors["held heat"] < DAT
    if case == "curved":
        assert errors["nodal stress"] < 5 * FRD
