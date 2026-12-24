"""Load vectors on straight-sided meshes against closed-form totals, moments and element shares.

Tolerance for totals and moments: 1e-12 relative (``RTOL``).
"""

import numpy as np
import pytest

from fea.core.errors import InputError, MeshError
from fea.core.materials import Material, get_material
from fea.core.mesh import Mesh, boundary_tris
from fea.core.testing import BOX_FACES, box_mesh, tet4_to_tet10
from fea.fem import loads
from fea.fem.elemgeom import tet_geometry
from fea.fem.shape import tet10_shape, tet_rule_degree

RTOL = 1e-12
SIZE = (2.0, 1.0, 0.5)
STEEL = get_material("steel")
#: face id -> (outward normal, area, centroid) of the SIZE box
BOX = {
    1: ((-1, 0, 0), 0.5, (0.0, 0.5, 0.25)),
    2: ((1, 0, 0), 0.5, (2.0, 0.5, 0.25)),
    3: ((0, -1, 0), 1.0, (1.0, 0.0, 0.25)),
    4: ((0, 1, 0), 1.0, (1.0, 1.0, 0.25)),
    5: ((0, 0, -1), 2.0, (1.0, 0.5, 0.0)),
    6: ((0, 0, 1), 2.0, (1.0, 0.5, 0.5)),
}


@pytest.fixture(scope="module")
def mesh() -> Mesh:
    return box_mesh(SIZE, (4, 2, 2))


def close(got, want, scale=None):
    got, want = np.asarray(got, dtype=float), np.asarray(want, dtype=float)
    scale = np.abs(want).max() if scale is None else scale
    return np.abs(got - want).max() <= RTOL * scale


def test_face_area(mesh):
    for fid, (_, area, _) in BOX.items():
        assert loads.face_area(mesh, fid) == pytest.approx(area, rel=RTOL)
    assert loads.face_area(mesh, [2, 4, 6]) == pytest.approx(3.5, rel=RTOL)
    assert loads.face_area(mesh, [2, 2]) == pytest.approx(0.5, rel=RTOL)  # a repeated id counts once
    for degree in (2, 4, 6, 8):  # flat triangles: every rule is exact
        assert loads.face_area(mesh, 6, degree=degree) == pytest.approx(2.0, rel=RTOL)


def test_traction_total_and_moment(mesh):
    t = np.array([3.0e4, -1.2e5, 7.5e4])
    for fid, (_, area, centroid) in BOX.items():
        force, moment = loads.resultant(mesh, loads.traction_vector(mesh, fid, t))
        assert close(force, area * t)
        assert close(moment, area * np.cross(centroid, t))


def test_force_total_and_moment(mesh):
    total = np.array([1.0e3, -2.5e3, 4.0e2])
    f = loads.force_vector(mesh, BOX_FACES["x1"], total)
    force, moment = loads.resultant(mesh, f)
    assert close(force, total)
    assert close(moment, np.cross(BOX[2][2], total))
    # about the face centroid a uniform traction has no moment
    assert np.abs(loads.resultant(mesh, f, about=BOX[2][2])[1]).max() <= RTOL * np.abs(total).max()
    # two faces at once: one uniform traction force / (A2 + A4)
    f24 = loads.force_vector(mesh, [2, 4], total)
    force, moment = loads.resultant(mesh, f24)
    centroid = (0.5 * np.array(BOX[2][2]) + 1.0 * np.array(BOX[4][2])) / 1.5
    assert close(force, total) and close(moment, np.cross(centroid, total))
    assert np.allclose(f24, loads.traction_vector(mesh, [2, 4], total / 1.5), rtol=1e-13, atol=0.0)


def test_force_is_zero_off_the_face(mesh):
    f = loads.force_vector(mesh, 2, (1.0, 2.0, 3.0)).reshape(-1, 3)
    off = np.setdiff1d(np.arange(mesh.n_nodes), mesh.face_nodes(2))
    assert not f[off].any()
    # a flat TRI6 under uniform traction: corners carry nothing, mid-edge nodes a third each
    corners = np.unique(mesh.tris[mesh.face_tris(2), :3])
    assert np.abs(f[corners]).max() <= 1e-15


def test_pressure_resultants(mesh):
    p = 2.5e5
    total = np.zeros(3)
    for fid, (normal, area, centroid) in BOX.items():
        force, moment = loads.resultant(mesh, loads.pressure_vector(mesh, fid, p))
        want = -p * area * np.array(normal, dtype=float)  # positive pressure pushes into the body
        assert close(force, want)
        assert close(moment, np.cross(centroid, want))
        total += force
    assert np.abs(total).max() <= RTOL * p * 2.0
    force, moment = loads.resultant(mesh, loads.pressure_vector(mesh, list(BOX), p))
    assert np.abs(force).max() <= RTOL * p * 2.0 and np.abs(moment).max() <= RTOL * p * 2.0


def test_pressure_equals_normal_traction_on_a_plane(mesh):
    p = 1.0e6
    assert np.allclose(
        loads.pressure_vector(mesh, 4, p), loads.traction_vector(mesh, 4, (0.0, -p, 0.0)), rtol=1e-13, atol=1e-9
    )


def test_gravity_total_and_moment(mesh):
    g = np.array([0.3, -0.2, -9.80665])
    force, moment = loads.resultant(mesh, loads.gravity_vector(mesh, {1: STEEL}, g))
    mass = STEEL.density * 1.0
    assert close(force, mass * g)
    assert close(moment, mass * np.cross((1.0, 0.5, 0.25), g))


def test_gravity_two_materials(mesh):
    centroid_x = mesh.nodes[mesh.tets[:, :4]].mean(axis=1)[:, 0]
    two = Mesh(mesh.nodes, mesh.tets, np.where(centroid_x < 1.0, 1, 2), mesh.tris, mesh.tri_face, mesh.tri_tet, mesh.tri_local)
    alu = get_material("aluminum_6061_t6")
    g = np.array([0.0, 0.0, -9.80665])
    force, moment = loads.resultant(two, loads.gravity_vector(two, {1: STEEL, 2: alu}, g))
    m1, m2 = STEEL.density * 0.5, alu.density * 0.5
    assert close(force, (m1 + m2) * g)
    assert close(moment, np.cross(m1 * np.array([0.5, 0.5, 0.25]) + m2 * np.array([1.5, 0.5, 0.25]), g))
    with pytest.raises(InputError) as err:
        loads.gravity_vector(two, {1: STEEL}, g)
    assert err.value.code == "missing_material"


def test_gravity_shares_of_a_straight_tet10():
    """Consistent body force on a straight TET10: corners get -V/20 each, mid-edge nodes +V/5."""
    points = np.array([(0.1, 0.0, 0.2), (1.3, 0.2, 0.0), (0.2, 0.9, 0.1), (0.4, 0.3, 1.1)])
    nodes, tets = tet4_to_tet10(points, np.array([[0, 1, 2, 3]]))
    tris, tri_tet, tri_local = boundary_tris(tets)
    one = Mesh(nodes, tets, np.ones(1), tris, np.ones(len(tris)), tri_tet, tri_local)
    one.validate()
    volume = float(one.corner_volumes()[0])
    rho, g = 1234.5, 9.80665
    mat = Material(name="m", youngs_modulus=1e9, poisson_ratio=0.3, density=rho)
    fz = loads.gravity_vector(one, {1: mat}, (0.0, 0.0, -g)).reshape(-1, 3)[:, 2]
    weight = rho * g * volume
    assert np.abs(fz[:4] - weight / 20.0).max() <= RTOL * weight  # corners pull up: a negative share
    assert np.abs(fz[4:] + weight / 5.0).max() <= RTOL * weight
    assert fz.sum() == pytest.approx(-weight, rel=RTOL)


def _moment(i: int, j: int, k: int) -> float:
    """Integral of x^i y^j z^k over the SIZE box."""
    return float(np.prod([L ** (n + 1) / (n + 1) for L, n in zip(SIZE, (i, j, k), strict=True)]))


def test_thermal_load_virtual_work(mesh):
    """u . f_thermal = beta * integral(dT * div u) for any displacement field the mesh can represent."""
    beta = STEEL.youngs_modulus * STEEL.thermal_expansion / (1.0 - 2.0 * STEEL.poisson_ratio)
    x, y, z = mesh.nodes.T
    a, bx, by, bz = 40.0, 12.0, -7.0, 30.0
    f = loads.thermal_load_vector(mesh, {1: STEEL}, a + bx * x + by * y + bz * z)
    # linear displacement u = G x: div u = trace(G)
    G = np.array([[1.0, 0.3, -0.2], [0.1, -2.0, 0.4], [0.0, 0.5, 0.7]])
    want = beta * np.trace(G) * (a * _moment(0, 0, 0) + bx * _moment(1, 0, 0) + by * _moment(0, 1, 0) + bz * _moment(0, 0, 1))
    assert (mesh.nodes @ G.T).ravel() @ f == pytest.approx(want, rel=RTOL)
    # quadratic displacement u = (x^2, y z, 0): div u = 2 x + z
    u = np.column_stack([x**2, y * z, np.zeros_like(x)])
    want = beta * (
        2 * a * _moment(1, 0, 0) + a * _moment(0, 0, 1) + 2 * bx * _moment(2, 0, 0) + bx * _moment(1, 0, 1)
        + 2 * by * _moment(1, 1, 0) + by * _moment(0, 1, 1) + 2 * bz * _moment(1, 0, 1) + bz * _moment(0, 0, 2)
    )
    assert u.ravel() @ f == pytest.approx(want, rel=RTOL)
    # quadratic temperature with quadratic displacement is a cubic integrand: exact from degree 3 on
    f3 = loads.thermal_load_vector(mesh, {1: STEEL}, x**2, degree=3)
    assert u.ravel() @ f3 == pytest.approx(beta * (2 * _moment(3, 0, 0) + _moment(2, 0, 1)), rel=RTOL)


def test_thermal_load_is_self_equilibrated(mesh):
    rng = np.random.default_rng(7)
    f = loads.thermal_load_vector(mesh, {1: STEEL}, rng.uniform(-50.0, 120.0, mesh.n_nodes))
    force, moment = loads.resultant(mesh, f)
    scale = np.abs(f).max()
    assert scale > 0.0 and np.abs(force).max() <= 1e-12 * scale and np.abs(moment).max() <= 1e-12 * scale
    # a scalar means a uniform change
    assert np.array_equal(loads.thermal_load_vector(mesh, {1: STEEL}, 25.0), loads.thermal_load_vector(mesh, {1: STEEL}, np.full(mesh.n_nodes, 25.0)))


def test_thermal_load_needs_an_expansion_coefficient(mesh):
    bare = Material(name="bare", youngs_modulus=1e9, poisson_ratio=0.3, density=1000.0)
    with pytest.raises(InputError) as err:
        loads.thermal_load_vector(mesh, {1: bare}, 10.0)
    assert err.value.code == "missing_thermal_expansion" and err.value.hint
    assert not loads.thermal_load_vector(mesh, {1: bare}, 0.0).any()  # no change, no need for the coefficient


def test_body_loads_match_the_shared_element_mapping():
    """The gradient-free Jacobian used for body loads agrees with ``elemgeom.tet_geometry`` to 1e-13."""
    box = box_mesh((1.0, 1.0, 0.5), (2, 3, 2))
    r, theta = 0.6 + 0.4 * box.nodes[:, 0], 0.5 * np.pi * box.nodes[:, 1] + 0.3 * box.nodes[:, 2]
    curved = Mesh(np.column_stack([r * np.cos(theta), r * np.sin(theta), box.nodes[:, 2]]), box.tets, box.tet_body,
                  box.tris, box.tri_face, box.tri_tet, box.tri_local)
    curved.validate()
    dT = np.random.default_rng(1).uniform(-30.0, 80.0, curved.n_nodes)
    beta = STEEL.youngs_modulus * STEEL.thermal_expansion / (1.0 - 2.0 * STEEL.poisson_ratio)
    for degree in (2, 3, 5):
        points, weights = tet_rule_degree(degree)
        dN_dx, wdet, _ = tet_geometry(curved.nodes, curved.tets, points, weights)
        N = tet10_shape(points)
        fe = beta * np.einsum("eq,eqai->eai", wdet * (dT[curved.tets] @ N.T), dN_dx)
        thermal = np.zeros((curved.n_nodes, 3))
        np.add.at(thermal, curved.tets.ravel(), fe.reshape(-1, 3))
        got = loads.thermal_load_vector(curved, {1: STEEL}, dT, degree=degree).reshape(-1, 3)
        assert np.abs(got - thermal).max() <= 1e-13 * np.abs(thermal).max()
        mass = np.zeros(curved.n_nodes)
        np.add.at(mass, curved.tets.ravel(), (STEEL.density * (wdet @ N)).ravel())
        got = loads.gravity_vector(curved, {1: STEEL}, (0.0, 0.0, 1.0), degree=degree).reshape(-1, 3)[:, 2]
        assert np.abs(got - mass).max() <= 1e-13 * np.abs(mass).max()


def test_chunking_and_determinism(mesh, monkeypatch):
    dT = np.linspace(-20.0, 60.0, mesh.n_nodes)

    def everything():
        return np.concatenate([
            loads.pressure_vector(mesh, [2, 4, 6], 1e5), loads.force_vector(mesh, [1, 3], (1.0, 2.0, 3.0)),
            loads.gravity_vector(mesh, {1: STEEL}, (0.0, 0.0, -9.81)), loads.thermal_load_vector(mesh, {1: STEEL}, dT),
        ])

    whole = everything()
    assert np.array_equal(whole, everything())  # a rerun is bit-identical
    monkeypatch.setattr(loads, "CHUNK_ELEMENTS", 7)
    assert np.allclose(everything(), whole, rtol=1e-12, atol=1e-12 * np.abs(whole).max())
    assert loads.face_area(mesh, [2, 4, 6]) == pytest.approx(3.5, rel=RTOL)


def test_bad_input(mesh):
    with pytest.raises(MeshError) as err:
        loads.face_area(mesh, 99)
    assert err.value.code == "unknown_face"
    with pytest.raises(InputError):
        loads.face_area(mesh, [])
    with pytest.raises(InputError):
        loads.traction_vector(mesh, 2, (1.0, 2.0))
    with pytest.raises(InputError):
        loads.pressure_vector(mesh, 2, float("nan"))
    with pytest.raises(InputError):
        loads.thermal_load_vector(mesh, {1: STEEL}, np.zeros(3))
    with pytest.raises(InputError):
        loads.resultant(mesh, np.zeros(5 * 3))
    # an inside-out element is reported, not integrated
    flipped = Mesh(mesh.nodes, mesh.tets[:, [0, 2, 1, 3, 6, 5, 4, 7, 9, 8]], mesh.tet_body, mesh.tris, mesh.tri_face, mesh.tri_tet, mesh.tri_local)
    for build in (lambda: loads.gravity_vector(flipped, {1: STEEL}, (0.0, 0.0, -9.81)), lambda: loads.thermal_load_vector(flipped, {1: STEEL}, 10.0)):
        with pytest.raises(MeshError) as err:
            build()
        assert err.value.code == "inverted_elements"
