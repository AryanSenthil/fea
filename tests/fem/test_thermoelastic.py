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
from fea.fem.thermoelastic import solve_thermal_stress, solve_transient_thermal_stress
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


# ------------------------------------------------------------------ in time
C_P = 460.0
METAL = STEEL.model_copy(update={"specific_heat": C_P})
T_START = 300.0


def timed(supports, thermal=(), loads=(), *, duration, dt, **extra) -> StudySpec:
    """A thermal stress study in time, from ``T_START``; the stress-free temperature stays ``T_REF``."""
    return study(supports, thermal, loads, thermal_options={"transient": True, "initial_temperature": T_START},
                 transient={"duration": duration, "initial_increment": dt}, **extra)


def test_a_blocked_block_heated_evenly_follows_the_closed_form():
    """Heat made evenly in a block that cannot expand: T = T0 + P t / (rho c V), and a pressure that grows with it.

    Backward Euler is exact for a rate that does not change, and the mesh holds a uniform field exactly, so the
    answer is right to rounding at every time. The stress-free temperature is not the one the run starts from.
    """
    size, power = (0.1, 0.05, 0.05), 400.0
    mesh = distorted(size, (4, 2, 2))
    spec = timed([rollers(1, 2, 3, 4, 5, 6)], [{"kind": "internal_heat", "power": power}], duration=60.0, dt=5.0)
    run = solve_transient_thermal_stress(mesh, spec, {1: METAL})
    assert run.n_steps == 12 and run.dt == 5.0 and np.allclose(run.times, 5.0 * np.arange(13), rtol=0, atol=1e-12)
    rate = power / (7850.0 * C_P * np.prod(size))  # K/s
    for time, state in zip(run.times, run.states, strict=True):
        change = T_START + rate * time - T_REF
        assert np.abs(state.delta_t - change).max() < 1e-9 * change
        want = -E * ALPHA * change / (1 - 2 * NU)  # the same in every direction
        assert np.abs(state.stress_ip[..., :3] - want).max() < 1e-9 * abs(want)
        assert np.abs(state.stress_ip[..., 3:]).max() < 1e-9 * abs(want)
        assert np.abs(state.displacement).max() < 1e-12 and state.stats["time"] == time


def slab_mean(fourier: float, terms: int = 200) -> float:
    """Mean of (T - T0) / (T1 - T0) in a slab with one face held at T1 from t = 0 and the other insulated."""
    n = 2 * np.arange(terms) + 1
    return float(1.0 - (8.0 / (np.pi * n) ** 2 * np.exp(-(n * np.pi / 2) ** 2 * fourier)).sum())


def test_a_wall_held_hot_loads_a_blocked_bar_as_the_series_says():
    """One end of a blocked bar is held hot from t = 0. The axial stress is uniform and follows the mean temperature:
    sigma = -E alpha (mean T - T_ref) / (1 - 2 nu), with the mean from the series of a slab. The error is that of
    backward Euler, first order: half the time step gives half the error.
    """
    L, hot, duration = 0.1, 400.0, 240.0
    mesh = box_mesh((L, 0.02, 0.02), (16, 1, 1))
    diffusivity = K_COND / (7850.0 * C_P)
    errors = {}
    for dt in (20.0, 10.0, 5.0):
        spec = timed([rollers(1, 2, 3, 4, 5, 6)], [fixed_temperature(1, hot)], duration=duration, dt=dt)
        run = solve_transient_thermal_stress(mesh, spec, {1: METAL}, output_every=int(round(60.0 / dt)))
        assert np.allclose(run.times, [0.0, 60.0, 120.0, 180.0, 240.0])
        worst = 0.0
        for time, state in zip(run.times[1:], run.states[1:], strict=True):
            mean = T_START + (hot - T_START) * slab_mean(diffusivity * time / L**2)
            want = -E * ALPHA * (mean - T_REF) / (1 - 2 * NU)
            wall = state.reaction_force[mesh.face_nodes(1), 0].sum() / 0.02**2  # the wall pushes back along +x
            # one axial stress everywhere, as far as elements with a linear strain follow a curved temperature
            assert np.abs(state.stress_ip[..., 0] + wall).max() < 2e-3 * abs(want)
            worst = max(worst, abs(-wall - want) / (E * ALPHA * (hot - T_START) / (1 - 2 * NU)))
        errors[dt] = worst
    print(f"[measured] axial stress against the series, over E alpha dT / (1 - 2 nu): {errors}")
    assert errors[5.0] < 6e-3
    assert errors[20.0] / errors[10.0] == pytest.approx(2.0, rel=0.25) and errors[10.0] / errors[5.0] == pytest.approx(2.0, rel=0.25)


def test_every_stored_time_is_the_static_answer_to_its_own_temperatures_and_loads():
    """Heat, a pressure and a wall that moves, each on its own history; the stored times are every second step."""
    L = 0.4
    histories = [{"name": "heat", "points": [(0.0, 0.2), (40.0, 1.0)]}, {"name": "wall", "points": [(0.0, 0.0), (20.0, 1.0)]},
                 {"name": "press", "points": [(0.0, 1.0), (40.0, 0.0)]}]
    mesh = distorted((L, 0.1, 0.1), (5, 2, 2))
    spec = timed(
        [rollers(1, 3, 5), held(2, ux=1.0e-4) | {"amplitude": "wall"}],
        [{"kind": "heat_flow", "faces": ids(4), "power": 200.0, "amplitude": "heat"}, fixed_temperature(3, 310.0)],
        [{"kind": "pressure", "faces": ids(6), "magnitude": 3.0e6, "amplitude": "press"}], amplitudes=histories,
        duration=40.0, dt=4.0)
    run = solve_transient_thermal_stress(mesh, spec, {1: METAL}, output_every=2)
    assert np.allclose(run.times, [0.0, 8.0, 16.0, 24.0, 32.0, 40.0]) and run.stats["n_stored"] == 6
    heat = th.solve_transient(th.assemble_thermal(mesh, spec, {1: METAL}), th.assemble_capacity(mesh, {1: METAL}),
                              initial=T_START, duration=40.0, dt=4.0)
    for k, (time, state) in enumerate(zip(run.times, run.states, strict=True)):
        assert np.array_equal(state.temperature, heat.temperatures[2 * k])
        alone = solve_thermal_stress(mesh, spec, {1: METAL}, temperature=heat.temperatures[2 * k], time=float(time))
        scale = np.abs(alone.displacement).max()
        assert np.abs(state.displacement - alone.displacement).max() < ROUND_OFF * scale
        assert np.abs(state.stress_ip - alone.stress_ip).max() < ROUND_OFF * np.abs(alone.stress_ip).max()
        assert np.abs(state.reaction_force - alone.reaction_force).max() < 1e-8 * np.abs(alone.reaction_force).max()
        moved = float(np.interp(time, [0.0, 20.0], [0.0, 1.0])) * 1.0e-4
        assert np.abs(state.displacement[mesh.face_nodes(2), 0] - moved).max() < 1e-15
        # what a time of a transient has and a given field has not: the heat the held wall puts in, and the flux
        assert state.heat_flux.shape == (mesh.n_nodes, 3) and state.thermal_system is not None
        assert np.array_equal(state.reaction_heat, heat.reaction_heat(2 * k), equal_nan=True)
    assert np.isnan(run.states[0].reaction_heat[mesh.face_nodes(3)]).all()  # a jump at the start has no finite heat flow

    steps = run.result_steps()
    assert [(s.index, s.kind, s.value) for s in steps] == [(k, "time", 8.0 * k) for k in range(6)]
    assert steps[-1].label == "time 40 s" and steps[-1].meta["time_step"] == 4.0
    assert set(steps[-1].node_fields) == {"displacement", "temperature", "stress", "strain", "reaction_force", "reaction_heat",
                                          "heat_flux"}
    json.dumps(steps[-1].meta)
    json.dumps(run.stats)
    assert run.stats["scheme"] == "backward_euler" and run.stats["response"] == "static"
    assert any("no mass enters" in note for note in run.notes)


@pytest.mark.parametrize("moving", [False, True])
def test_the_solver_meets_one_matrix_per_kind_in_time(moving):
    """All thermal steps share one matrix object and all static solves another, so each is factored once."""
    seen = []

    def spy(A, b):
        if not any(A is known for known in seen):
            seen.append(A)
        return th.default_solve(A, b)

    mesh = box_mesh((0.2, 0.1, 0.1), (2, 1, 1))
    wall = held(2, ux=1.0e-5) | ({"amplitude": "wall"} if moving else {})
    spec = timed([rollers(1, 3, 5), wall], [fixed_temperature(1, 350.0)], duration=30.0, dt=5.0,
                 amplitudes=[{"name": "wall", "points": [(0.0, 0.0), (30.0, 1.0)]}])
    run = solve_transient_thermal_stress(mesh, spec, {1: METAL}, solve=spy)
    assert len(run.states) == 7
    assert [A.shape[0] for A in seen] == [mesh.n_nodes - mesh.face_nodes(1).size, run.states[0].constraints.n_free]
    last = run.states[-1].displacement[mesh.face_nodes(2), 0]
    assert np.abs(last - 1.0e-5).max() < 1e-18


def test_with_a_step_that_adapts_the_stored_times_are_those_of_the_output_interval():
    """``time_tolerance`` hands the temperatures to the adaptive stepper; every stored time still gets its static answer."""
    mesh = box_mesh((0.1, 0.02, 0.02), (8, 1, 1))
    spec = timed([rollers(1, 2, 3, 4, 5, 6)], [fixed_temperature(1, 400.0)], duration=240.0, dt=10.0)
    spec = spec.model_copy(update={"transient": spec.transient.model_copy(update={"output_interval": 60.0})})
    run = solve_transient_thermal_stress(mesh, spec, {1: METAL}, time_tolerance=1e-3)
    assert np.allclose(run.times, [0.0, 60.0, 120.0, 180.0, 240.0]) and run.stats["adaptive_time_step"]
    assert run.thermal.n_steps > 24 and run.thermal.stats["shortest_step"] < 1.0 and np.array_equal(run.kept, np.arange(5))
    for time, state in zip(run.times, run.states, strict=True):
        alone = solve_thermal_stress(mesh, spec, {1: METAL}, temperature=state.temperature, time=float(time))
        assert np.abs(state.stress_ip - alone.stress_ip).max() <= ROUND_OFF * np.abs(alone.stress_ip).max()
    steps = run.result_steps()
    assert [s.meta["time_step"] for s in steps[1:]] == list(run.thermal.steps[1:]) and steps[0].meta["time_step"] == run.dt
    with pytest.raises(InputError) as err:  # every step stored, and more of them than allowed
        solve_transient_thermal_stress(mesh, timed([rollers(1, 2, 3, 4, 5, 6)], [fixed_temperature(1, 400.0)], duration=240.0, dt=10.0),
                                       {1: METAL}, time_tolerance=1e-3, max_stored_values=10 * mesh.n_nodes)
    assert err.value.code == "too_many_stored_times"


def test_with_bdf2_the_chain_in_time_meets_the_same_chain_with_a_very_fine_step():
    """The blocked bar with one end held hot, temperatures by BDF2 (``time_scheme="bdf2"``), against steps of 0.25 s.

    The static solves are the same, so the stress at the stored times is off by the time error of the temperatures
    alone. Backward Euler halves it when the step is halved. BDF2 divides it by four, and by nearly five while the
    steps are still long for the first stored time, which is 60 s after the sudden start.
    """
    L, hot, duration = 0.1, 400.0, 240.0
    mesh = box_mesh((L, 0.02, 0.02), (16, 1, 1))
    scale = E * ALPHA * (hot - T_START) / (1 - 2 * NU)

    def chain(dt, scheme):
        spec = timed([rollers(1, 2, 3, 4, 5, 6)], [fixed_temperature(1, hot)], duration=duration, dt=dt)
        run = solve_transient_thermal_stress(mesh, spec, {1: METAL}, output_every=int(round(60.0 / dt)), time_scheme=scheme)
        assert np.allclose(run.times, [0.0, 60.0, 120.0, 180.0, 240.0]) and run.stats["scheme"] == scheme
        return run

    fine = chain(0.25, "bdf2")
    STEPS = (20.0, 10.0, 5.0, 2.5)
    errors = {}
    for scheme in ("backward_euler", "bdf2"):
        for dt in STEPS:
            run = chain(dt, scheme)
            stress = max(np.abs(a.stress_ip - b.stress_ip).max() for a, b in zip(run.states[1:], fine.states[1:], strict=True)) / scale
            heat = max(np.abs(a.temperature - b.temperature).max() for a, b in zip(run.states[1:], fine.states[1:], strict=True))
            errors[scheme, dt] = (float(stress), float(heat) / (hot - T_START))
    other = chain(0.25, "backward_euler")
    apart = max(np.abs(a.stress_ip - b.stress_ip).max() for a, b in zip(other.states[1:], fine.states[1:], strict=True)) / scale
    print(f"[measured] stress and temperature against steps of 0.25 s, over E alpha dT / (1 - 2 nu) and dT: "
          f"{ {key: (f'{s:.2e}', f'{t:.2e}') for key, (s, t) in errors.items()} }; backward Euler with 0.25 s is {apart:.2e} away")
    # measured, stress: backward Euler 3.13e-2, 1.58e-2, 7.95e-3, 3.98e-3 (falls by 1.97, 1.99, 2.00); BDF2 2.20e-2, 4.50e-3,
    # 9.08e-4, 2.15e-4 (falls by 4.89, 4.95, 4.22). Temperature: backward Euler falls by 1.97, 1.99, 2.00; BDF2 by 4.84, 5.10,
    # 4.27. Backward Euler with steps of 0.25 s is 3.96e-4 from the reference.
    for which in (0, 1):
        be = np.array([errors["backward_euler", dt][which] for dt in STEPS])
        second = np.array([errors["bdf2", dt][which] for dt in STEPS])
        print(f"[measured] {('stress', 'temperature')[which]}: backward Euler falls by {be[:-1] / be[1:]}, BDF2 by {second[:-1] / second[1:]}")
        assert np.all(be[:-1] / be[1:] > 1.9) and np.all(be[:-1] / be[1:] < 2.1)
        assert np.all(second[:-1] / second[1:] > 3.8) and np.all(second[:-1] / second[1:] < 5.2)
        assert second[-1] < be[-1] / 10
    assert errors["bdf2", 2.5][0] < 3e-4 and apart < 5e-4  # measured 2.15e-4 and 3.96e-4: both sit on fixed step counts


def test_with_bdf2_a_stored_time_on_a_jump_of_a_power_carries_the_power_its_step_took():
    """A blocked block heated by a power that is switched off at 30 s of 60 s, in steps of 5 s, with BDF2.

    The step that ends on the jump takes the power from before it (``fea.fem.thermal.solve_transient``), so the heat
    system of the state at 30 s has to carry that power: the heat balance of the state closes with it and not with
    the power after the jump. With backward Euler the state carries the power after the jump, as it always did.
    """
    mesh = box_mesh((0.1, 0.05, 0.05), (2, 1, 1))
    spec = timed([rollers(1, 2, 3, 4, 5, 6)], [{"kind": "internal_heat", "power": 400.0, "amplitude": "on"}, fixed_temperature(1, T_START)],
                 amplitudes=[{"name": "on", "points": [(0.0, 1.0), (30.0, 1.0), (30.0, 0.0), (60.0, 0.0)]}], duration=60.0, dt=5.0)
    for scheme, power in (("bdf2", 400.0), ("backward_euler", 0.0)):
        run = solve_transient_thermal_stress(mesh, spec, {1: METAL}, time_scheme=scheme)
        k = int(np.argmin(np.abs(run.times - 30.0)))
        assert run.times[k] == 30.0
        heat = run.thermal
        closes = []
        for j in (k, k + 1):
            state = run.states[j]
            made = sum(float(term.f.sum()) for term in state.thermal_system.terms if term.kind == "internal_heat")
            assert made == pytest.approx(power if j == k else 0.0, rel=1e-12, abs=1e-9)
            closes.append(th.heat_balance(state.thermal_system, state.temperature, capacity=run.capacity, rate=heat.rate(j)).relative)
        other = th.heat_balance(run.thermal_system, run.states[k].temperature, capacity=run.capacity, rate=heat.rate(k), time=30.0).relative
        print(f"[measured] {scheme}: the heat balance of the state at 30 s closes to {closes[0]:.1e} with the power its step took "
              f"({power:g} W), to {other:.2f} with the power after the jump; the state after it to {closes[1]:.1e}")
        assert max(closes) < 2e-12  # measured 1.1e-13 at worst, which is round-off
        if scheme == "bdf2":
            assert other > 0.5 and heat.stats["restarts"] == 1  # measured 1.19: the 400 W would be missing


def test_bdf2_in_the_chain_in_time_is_named_and_a_scheme_that_is_not_built_is_refused_by_name():
    seen = []

    def spy(A, b):
        if not any(A is known for known in seen):
            seen.append(A)
        return th.default_solve(A, b)

    mesh = box_mesh((0.2, 0.1, 0.1), (2, 1, 1))
    spec = timed([rollers(1, 3, 5), held(2, ux=1.0e-5)], [fixed_temperature(1, 350.0)], duration=30.0, dt=5.0)
    run = solve_transient_thermal_stress(mesh, spec, {1: METAL}, solve=spy, time_scheme="bdf2")
    assert run.stats["scheme"] == "bdf2" and run.thermal.stats["start_steps"] == 2 and len(run.states) == 7
    # two thermal matrices, of the backward-Euler steps of the start and of BDF2, and one for all the static solves
    n_heat = mesh.n_nodes - mesh.face_nodes(1).size
    assert [A.shape[0] for A in seen] == [n_heat, n_heat, run.states[0].constraints.n_free]
    heat = th.solve_transient(th.assemble_thermal(mesh, spec, {1: METAL}), th.assemble_capacity(mesh, {1: METAL}),
                              initial=T_START, duration=30.0, dt=5.0, scheme="bdf2")
    assert all(np.array_equal(state.temperature, T) for state, T in zip(run.states, heat.temperatures, strict=True))
    assert np.array_equal(run.thermal.final_rate, heat.final_rate)

    spec = spec.model_copy(update={"transient": spec.transient.model_copy(update={"output_interval": 10.0})})
    steps = {scheme: solve_transient_thermal_stress(mesh, spec, {1: METAL}, time_tolerance=1e-3, time_scheme=scheme)
             for scheme in ("backward_euler", "bdf2")}
    assert steps["bdf2"].stats["scheme"] == "bdf2" and steps["bdf2"].stats["adaptive_time_step"]
    print(f"[measured] steps that adapt in the chain: {steps['backward_euler'].thermal.n_steps} with backward Euler, "
          f"{steps['bdf2'].thermal.n_steps} with BDF2")
    assert steps["bdf2"].thermal.n_steps < steps["backward_euler"].thermal.n_steps

    seen.clear()
    with pytest.raises(NotSupportedError) as err:
        solve_transient_thermal_stress(mesh, spec, {1: METAL}, solve=spy, time_scheme="crank_nicolson")
    assert err.value.code == "heat_time_scheme" and "'crank_nicolson'" in err.value.message and not seen


def test_what_the_chain_in_time_refuses():
    mesh = box_mesh((0.2, 0.1, 0.1), (2, 1, 1))
    supports, thermal = [rollers(1, 2, 3, 5)], [fixed_temperature(1, 350.0)]
    cases = {
        "missing_transient": study(supports, thermal),
        "explicit_thermal": timed(supports, thermal, duration=10.0, dt=1.0).model_copy(
            update={"transient": timed(supports, thermal, duration=10.0, dt=1.0).transient.model_copy(update={"scheme": "explicit"})}),
        "temperature_given_twice": timed(supports, thermal, duration=10.0, dt=1.0).model_copy(update={"temperature_from": "earlier"}),
        "unconstrained": timed([], thermal, duration=10.0, dt=1.0),
    }
    for code, spec in cases.items():
        with pytest.raises((InputError, NotSupportedError)) as err:
            solve_transient_thermal_stress(mesh, spec, {1: METAL})
        assert err.value.code == code, (code, err.value.code)
        if code == "explicit_thermal":  # the words are true of what is built
            assert err.value.message == "transient heat conduction is integrated with an implicit scheme only (backward Euler or BDF2)"
    with pytest.raises(InputError) as err:  # the capacity needs a specific heat
        solve_transient_thermal_stress(mesh, timed(supports, thermal, duration=10.0, dt=1.0), {1: STEEL})
    assert "specific heat" in str(err.value) or "specific_heat" in str(err.value)
    with pytest.raises(InputError) as err:
        solve_transient_thermal_stress(mesh, timed(supports, thermal, duration=10.0, dt=1.0), {1: METAL}, rule_points=5)
    assert err.value.code == "bad_rule"


@pytest.mark.ccx
def test_same_mesh_thermal_stress_in_time_matches_calculix(tmp_path):
    """CalculiX's temperature-displacement step, with its rules for faces and for the heat capacity.

    CalculiX integrates the mechanical part as dynamics; with time steps far above the periods of the bar that is
    the static answer. Its stress-free state is the initial one, so the two temperatures are set equal here.
    """
    from fea.ccx.solve import run_ccx_study

    mesh = box_mesh((0.5, 0.2, 0.1), (6, 2, 1))
    pulse = {"name": "pulse", "points": [(0.0, 0.0), (4.0, 1.0), (10.0, 0.25)]}
    spec = timed(
        [{"kind": "fixed", "faces": ids(1)}],
        [fixed_temperature(1, 350.0), {"kind": "heat_flux", "faces": ids(3), "flux": 5.0e3, "amplitude": "pulse"},
         {"kind": "internal_heat", "power": 200.0, "amplitude": "pulse"},
         {"kind": "convection", "faces": ids(5), "coefficient": 40.0, "ambient_temperature": 290.0}],
        [{"kind": "pressure", "faces": ids(2), "magnitude": 2.0e6, "amplitude": "pulse"}], amplitudes=[pulse],
        duration=10.0, dt=1.0).model_copy(update={"reference_temperature": T_START})
    run = solve_transient_thermal_stress(mesh, spec, {1: METAL}, surface_degree=th.CCX_SURFACE_RULE_DEGREE, capacity_points=4)
    theirs = run_ccx_study(mesh, spec, {1: METAL}, workdir=tmp_path, threads=4)
    assert [s.value for s in theirs.steps] == pytest.approx(list(run.times[1:]))
    worst = dict.fromkeys(("temperature", "displacement", "stress at points", "reaction force"), 0.0)

    def off(ours, other, scale=None):
        return float(np.abs(ours - other).max() / (np.abs(other).max() if scale is None else scale))

    for state, step in zip(run.states[1:], theirs.steps, strict=True):
        rise = np.abs(state.temperature - T_START).max()
        worst["temperature"] = max(worst["temperature"], off(state.temperature, step.node_fields["temperature"], rise))
        worst["displacement"] = max(worst["displacement"], off(state.displacement, step.node_fields["displacement"]))
        worst["stress at points"] = max(worst["stress at points"], off(state.stress_ip, step.elem_fields["stress_ip"]))
        worst["reaction force"] = max(worst["reaction force"], off(state.reaction_force, step.node_fields["reaction_force"]))
    print(f"[measured] worst over the ten increments: {worst}")
    assert max(worst.values()) < 1e-4, worst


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


def test_element_matrices_from_outside_are_asked_for_once_each_and_used():
    """``matrices=`` stands in for the assembly (a study runner hands in matrices from its own device): one call per matrix, in
    the order the chain needs them, and the answer is that of the matrices given."""
    from fea.fem.assembly import assemble_stiffness

    mesh = box_mesh((0.2, 0.1, 0.1), (4, 2, 2))
    build = {"conductivity": lambda: th.assemble_conductivity(mesh, {1: METAL}), "capacity": lambda: th.assemble_capacity(mesh, {1: METAL}),
             "stiffness": lambda: assemble_stiffness(mesh, {1: METAL})}
    asked = []

    def matrices(kind, scale=1.0):
        asked.append(kind)
        return scale * build[kind]()

    steady = study([rollers(1, 3, 5)], [fixed_temperature(1, 350.0), fixed_temperature(2, 300.0)])
    own, given = solve_thermal_stress(mesh, steady, {1: METAL}), solve_thermal_stress(mesh, steady, {1: METAL}, matrices=matrices)
    assert asked == ["conductivity", "stiffness"]
    assert np.array_equal(own.temperature, given.temperature) and np.array_equal(own.displacement, given.displacement)

    asked.clear()
    solve_thermal_stress(mesh, steady, {1: METAL}, temperature=320.0, matrices=matrices)
    assert asked == ["stiffness"]  # a temperature that is given needs no conductivity matrix

    asked.clear()
    in_time = timed([rollers(1, 3, 5)], [fixed_temperature(1, 350.0)], duration=40.0, dt=10.0)
    own = solve_transient_thermal_stress(mesh, in_time, {1: METAL})
    given = solve_transient_thermal_stress(mesh, in_time, {1: METAL}, matrices=matrices)
    assert asked == ["conductivity", "capacity", "stiffness"]
    for a, b in zip(own.states, given.states, strict=True):
        assert np.array_equal(a.temperature, b.temperature) and np.array_equal(a.displacement, b.displacement)

    # they are the matrices that are used: ten times the heat capacity is a slower rise
    slow = solve_transient_thermal_stress(mesh, in_time, {1: METAL}, matrices=lambda kind: matrices(kind, 10.0 if kind == "capacity" else 1.0))
    assert slow.states[-1].temperature.mean() < own.states[-1].temperature.mean() - 1.0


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
    assert thermoelastic.__all__ == ["ThermalStressSolution", "TransientThermalStress", "solve_thermal_stress",
                                     "solve_transient_thermal_stress"]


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
